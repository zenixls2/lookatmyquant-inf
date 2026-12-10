use aho_corasick::{AhoCorasick, MatchKind};
use fancy_regex::Regex;
use serde_json::{json, Value};
use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap, HashSet},
    ffi::{c_char, CStr},
    fs,
    path::Path,
    ptr, slice, str,
    sync::LazyLock,
};

type Result<T> = std::result::Result<T, String>;
const MARKERS: [(&str, &str); 10] = [
    ("user", "<|message_user|>"),
    ("model", "<|message_model|>"),
    ("system", "<|message_system|>"),
    ("tool", "<|message_tool|>"),
    ("text", "<|content_text|>"),
    ("thinking", "<|content_thinking|>"),
    ("eos", "<|content_model_end_sampling|>"),
    ("end", "<|end_message|>"),
    ("tool_json", "<|content_invoke_tool_json|>"),
    ("tool_text", "<|content_invoke_tool_text|>"),
];
pub struct Tokenizer {
    vocab: HashMap<String, u32>,
    decoded: HashMap<u32, Vec<u8>, foldhash::fast::RandomState>,
    merges: HashMap<(u32, u32), (usize, u32), foldhash::fast::RandomState>,
    added: AhoCorasick,
    added_token_ids: Vec<u32>,
    bytes: Vec<char>,
    byte_ids: [u32; 256],
    regex: Regex,
    special: [u32; 10],
}
fn err(s: &str) -> String {
    s.into()
}
impl Tokenizer {
    fn load(path: &Path) -> Result<Self> {
        let data: Value = serde_json::from_slice(&fs::read(path).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
        let m = &data["model"];
        if m["type"] != "BPE"
            || m["ignore_merges"] != true
            || !data["normalizer"].is_null()
            || m["byte_fallback"] != false
            || !m["dropout"].is_null()
            || !m["unk_token"].is_null()
            || !m["continuing_subword_prefix"].is_null()
            || !m["end_of_word_suffix"].is_null()
            || !data["truncation"].is_null()
            || !data["padding"].is_null()
        {
            return Err(err("unsupported tokenizer model"));
        }
        let pre = &data["pre_tokenizer"];
        if pre["type"] != "Sequence"
            || pre["pretokenizers"].as_array().map(Vec::len) != Some(2)
            || pre["pretokenizers"][0]["type"] != "Split"
            || pre["pretokenizers"][0]["behavior"] != "Isolated"
            || pre["pretokenizers"][0]["invert"] != false
            || pre["pretokenizers"][1]["type"] != "ByteLevel"
            || pre["pretokenizers"][1]["add_prefix_space"] != false
            || pre["pretokenizers"][1]["use_regex"] != false
            || data["decoder"]["type"] != "ByteLevel"
            || data["post_processor"]["type"] != "ByteLevel"
        {
            return Err(err("unsupported tokenization pipeline"));
        }
        let regex = Regex::new(
            pre["pretokenizers"][0]["pattern"]["Regex"]
                .as_str()
                .ok_or("missing regex")?,
        )
        .map_err(|e| e.to_string())?;
        let mut vocab = HashMap::new();
        let mut reverse = HashMap::new();
        for (s, v) in m["vocab"].as_object().ok_or("missing vocab")? {
            let id = v
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or("invalid id")?;
            vocab.insert(s.clone(), id);
            reverse.insert(id, s.clone());
        }
        let mut merges = HashMap::with_hasher(foldhash::fast::RandomState::default());
        for (rank, pair) in m["merges"]
            .as_array()
            .ok_or("missing merges")?
            .iter()
            .enumerate()
        {
            let a = pair[0].as_str().ok_or("invalid merge")?;
            let b = pair[1].as_str().ok_or("invalid merge")?;
            merges.insert(
                (
                    *vocab.get(a).ok_or("missing merge input")?,
                    *vocab.get(b).ok_or("missing merge input")?,
                ),
                (
                    rank,
                    *vocab
                        .get(&format!("{a}{b}"))
                        .ok_or("missing merge output")?,
                ),
            );
        }
        let mut added = Vec::new();
        let mut added_ids = HashSet::new();
        for item in data["added_tokens"]
            .as_array()
            .ok_or("missing added tokens")?
        {
            if item["single_word"] != false
                || item["lstrip"] != false
                || item["rstrip"] != false
                || item["normalized"] != false
                || item["special"] != true
            {
                return Err(err("unsupported added token"));
            }
            let s = item["content"]
                .as_str()
                .ok_or("missing added token")?
                .to_owned();
            let id = item["id"]
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or("invalid id")?;
            vocab.insert(s.clone(), id);
            reverse.insert(id, s.clone());
            added.push((s, id));
            added_ids.insert(id);
        }
        let added_token_ids = added.iter().map(|(_, id)| *id).collect();
        let added = AhoCorasick::builder()
            .match_kind(MatchKind::LeftmostLongest)
            .build(added.iter().map(|(s, _)| s))
            .map_err(|e| e.to_string())?;
        let mut bytes = Vec::new();
        let mut extra = 256;
        for b in 0..=255 {
            let c = if (33..=126).contains(&b)
                || (161..=172).contains(&b)
                || (174..=255).contains(&b)
            {
                b
            } else {
                let n = extra;
                extra += 1;
                n
            };
            bytes.push(char::from_u32(c).unwrap());
        }
        let byte_map: HashMap<char, u8> = bytes
            .iter()
            .enumerate()
            .map(|(i, c)| (*c, i as u8))
            .collect();
        let mut byte_ids = [0; 256];
        for (i, c) in bytes.iter().enumerate() {
            byte_ids[i] = *vocab.get(&c.to_string()).ok_or("missing byte")?;
        }
        let mut decoded = HashMap::with_capacity_and_hasher(
            reverse.len(),
            foldhash::fast::RandomState::default(),
        );
        for (id, token) in reverse {
            let mut raw = Vec::new();
            if added_ids.contains(&id) {
                raw.extend(token.bytes());
            } else {
                for c in token.chars() {
                    if let Some(b) = byte_map.get(&c) {
                        raw.push(*b);
                    } else {
                        let mut buf = [0; 4];
                        raw.extend(c.encode_utf8(&mut buf).bytes());
                    }
                }
            }
            decoded.insert(id, raw);
        }
        let mut special = [0; 10];
        for (i, (_, marker)) in MARKERS.iter().enumerate() {
            special[i] = *vocab.get(*marker).ok_or("missing structural marker")?;
        }
        Ok(Self {
            vocab,
            decoded,
            merges,
            added,
            added_token_ids,
            bytes,
            byte_ids,
            regex,
            special,
        })
    }
    fn piece(&self, s: &str, out: &mut Vec<u32>) -> Result<()> {
        if s.is_empty() {
            return Ok(());
        }
        let encoded: String = s.bytes().map(|b| self.bytes[b as usize]).collect();
        if let Some(id) = self.vocab.get(&encoded) {
            out.push(*id);
            return Ok(());
        }
        let mut ids: Vec<u32> = s.bytes().map(|b| self.byte_ids[b as usize]).collect();
        if ids.len() > 32 {
            // Keep the original positions for deterministic leftmost tie-breaking.
            // Stale heap entries are discarded when their pair is no longer adjacent.
            let n = ids.len();
            let mut next: Vec<usize> = (1..=n).collect();
            let mut prev: Vec<usize> = (0..n).map(|i| i.checked_sub(1).unwrap_or(n)).collect();
            let mut heap = BinaryHeap::new();
            let push_pair = |heap: &mut BinaryHeap<_>, ids: &[u32], i, j| {
                if i < n && j < n {
                    if let Some(&(rank, merged)) = self.merges.get(&(ids[i], ids[j])) {
                        heap.push(Reverse((rank, i, j, ids[i], ids[j], merged)));
                    }
                }
            };
            for i in 0..n - 1 {
                push_pair(&mut heap, &ids, i, i + 1);
            }
            while let Some(Reverse((_, i, j, a, b, merged))) = heap.pop() {
                if next[i] != j || ids[i] != a || ids[j] != b {
                    continue;
                }
                ids[i] = merged;
                let k = next[j];
                next[i] = k;
                next[j] = n; // mark removed position
                if k < n {
                    prev[k] = i;
                }
                push_pair(&mut heap, &ids, prev[i], i);
                push_pair(&mut heap, &ids, i, k);
            }
            let mut i = 0;
            while i < n {
                out.push(ids[i]);
                i = next[i];
            }
            return Ok(());
        }
        while let Some((i, (_, id))) = ids
            .windows(2)
            .enumerate()
            .filter_map(|(i, p)| self.merges.get(&(p[0], p[1])).map(|r| (i, *r)))
            .min_by_key(|(i, (rank, _))| (*rank, *i))
        {
            ids[i] = id;
            ids.remove(i + 1);
        }
        out.extend(ids);
        Ok(())
    }
    fn ordinary(&self, s: &str, out: &mut Vec<u32>) -> Result<()> {
        let mut pos = 0;
        for m in self.regex.find_iter(s) {
            let m = m.map_err(|e| e.to_string())?;
            self.piece(&s[pos..m.start()], out)?;
            self.piece(m.as_str(), out)?;
            pos = m.end();
        }
        self.piece(&s[pos..], out)
    }
    fn encode(&self, s: &str) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        let mut pos = 0;
        for m in self.added.find_iter(s) {
            self.ordinary(&s[pos..m.start()], &mut out)?;
            out.push(self.added_token_ids[m.pattern().as_usize()]);
            pos = m.end();
        }
        self.ordinary(&s[pos..], &mut out)?;
        Ok(out)
    }
    fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for id in ids {
            if let Some(raw) = self.decoded.get(id) {
                bytes.extend_from_slice(raw);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}
fn truth(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}
fn py_string(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => "None".into(),
        Value::Bool(b) => if *b { "True" } else { "False" }.into(),
        _ => v.to_string(),
    }
}
fn stringify(v: &Value, sort: bool, spaces: bool) -> String {
    match v {
        Value::Array(a) => format!(
            "[{}]",
            a.iter()
                .map(|x| stringify(x, sort, spaces))
                .collect::<Vec<_>>()
                .join(if spaces { ", " } else { "," })
        ),
        Value::Object(o) => {
            let mut items: Vec<_> = o.iter().collect();
            if sort {
                items.sort_by_key(|(k, _)| *k);
            }
            format!(
                "{{{}}}",
                items
                    .iter()
                    .map(|(k, v)| format!(
                        "{}{}{}",
                        json!(k),
                        if spaces { ": " } else { ":" },
                        stringify(v, sort, spaces)
                    ))
                    .collect::<Vec<_>>()
                    .join(if spaces { ", " } else { "," })
            )
        }
        _ => v.to_string(),
    }
}
fn normalize(req: &Value) -> Result<Vec<Value>> {
    let messages = req["messages"]
        .as_array()
        .filter(|m| !m.is_empty())
        .ok_or("messages must be a non-empty list")?;
    let mut out = Vec::new();
    for m in messages {
        if !m.is_object() {
            return Err(err("each message must be an object"));
        }
        let role = match m["role"].as_str() {
            Some("developer") => "system",
            Some(r @ ("system" | "user" | "assistant" | "tool")) => r,
            _ => return Err(err("unsupported role")),
        };
        let content = match &m["content"] {
            Value::Array(parts) => {
                let mut s = String::new();
                for p in parts {
                    if let Some(t) = p.as_str() {
                        s.push_str(t);
                    } else if p.is_object() {
                        match p["type"].as_str() {
                            None | Some("text" | "input_text") => s.push_str(
                                p["text"]
                                    .as_str()
                                    .ok_or("text content parts require a string")?,
                            ),
                            Some("image_url" | "image" | "input_image") => {
                                s.push_str("[image omitted: this server is text-only]")
                            }
                            _ => {}
                        }
                    }
                }
                s
            }
            Value::Null => String::new(),
            v => py_string(v),
        };
        let mut n = json!({"role":role,"content":content});
        if role == "assistant" {
            if let Some(rc) = ["reasoning_content", "reasoning", "reasoning_text"]
                .iter()
                .map(|k| &m[*k])
                .find(|v| truth(v))
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
            {
                n["reasoning_content"] = json!(rc);
            }
            if !m["tool_calls"].is_null() {
                let mut calls = Vec::new();
                for tc in m["tool_calls"]
                    .as_array()
                    .ok_or("tool_calls must be an array")?
                {
                    let f = &tc["function"];
                    if !f.is_object() {
                        return Err(err("each tool call requires a function object"));
                    }
                    let mut args = f["arguments"].clone();
                    if let Some(s) = args.as_str() {
                        args = if s.trim().is_empty() {
                            json!({})
                        } else {
                            serde_json::from_str(s).unwrap_or_else(|_| json!({"input":s}))
                        };
                    }
                    if !args.is_object() {
                        args = json!({"input":args});
                    }
                    calls.push(json!({"id":tc["id"],"name":f.get("name").cloned().unwrap_or(json!("")),"args":args}));
                }
                n["calls"] = json!(calls);
            }
        } else if role == "tool" {
            for k in ["tool_call_id", "name"] {
                if truth(&m[k]) {
                    n[k] = m[k].clone();
                }
            }
        }
        out.push(n);
    }
    Ok(out)
}
fn frame(out: &mut String, role: &str, kind: &str, content: &str) {
    out.push_str(role);
    out.push_str(kind);
    out.push_str(content);
    out.push_str(MARKERS[7].1);
}
fn render(req: &Value, default_effort: &str, guard: bool) -> Result<(String, Value, Vec<String>)> {
    if !req.is_object() {
        return Err(err("request must be an object"));
    }
    let mut messages = normalize(req)?;
    if guard
        && !matches!(
            std::env::var("LAMQ_REPEAT_GUARD")
                .unwrap_or("1".into())
                .trim(),
            "0" | "false" | "no" | "off"
        )
    {
        static DIGITS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\d+").unwrap());
        static WS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s+").unwrap());
        let mut name = String::new();
        let mut sig = String::new();
        let mut streak = 0;
        for pair in messages.rchunks_exact(2) {
            let a = &pair[0];
            let t = &pair[1];
            if a["role"] != "assistant"
                || t["role"] != "tool"
                || t["content"].as_str().unwrap_or("").trim().chars().count() > 200
            {
                break;
            }
            let Some(c) = a["calls"].as_array().filter(|x| x.len() == 1) else {
                break;
            };
            let nm = py_string(&c[0]["name"]);
            if nm.is_empty() {
                break;
            }
            let raw = stringify(&c[0]["args"], true, true);
            let raw = DIGITS.replace_all(&raw, "");
            let arg = WS.replace_all(&raw, " ").trim().to_owned();
            if streak == 0 {
                name = nm;
                sig = arg;
            } else if name != nm || sig != arg {
                break;
            }
            streak += 1;
        }
        if streak >= 6 {
            messages.push(json!({"role":"user","content":format!("You have made nearly the same {name} call {streak} times in a row. Try a different step or give your answer.")}));
        }
    }
    if !req["functions"].is_null() || !req["function_call"].is_null() {
        return Err(err("use tools and tool_choice for function calls"));
    }
    let empty = vec![];
    let tools = if req["tools"].is_null() {
        &empty
    } else {
        req["tools"].as_array().ok_or("tools must be an array")?
    };
    let mut specs = Vec::new();
    let mut names = Vec::new();
    for t in tools {
        let f = &t["function"];
        let name = f["name"]
            .as_str()
            .filter(|s| !s.is_empty() && t["type"] == "function")
            .ok_or("each tool must declare a named function")?;
        names.push(name.to_owned());
        specs.push(json!({"description":if truth(&f["description"]){f["description"].clone()}else{json!("")},"name":name,"parameters":if truth(&f["parameters"]){f["parameters"].clone()}else{json!({})},"type":"function"}));
    }
    match req["tool_choice"].as_str() {
        Some("none") => {
            names.clear();
            specs.clear();
        }
        Some("auto") => {}
        _ if req["tool_choice"].is_null() => {}
        _ => return Err(err("supported tool_choice values are 'auto' and 'none'")),
    };
    names.sort();
    names.dedup();
    let mut effort = &req["reasoning_effort"];
    if effort.is_object() {
        effort = &effort["effort"];
    }
    let effort = if effort.is_null() {
        json!(default_effort)
    } else if let Some(s) = effort.as_str() {
        json!(s.trim().to_lowercase())
    } else {
        effort.clone()
    };
    let num = if let Some(s) = effort.as_str() {
        match s {
            "none" => "0",
            "minimal" => "0.1",
            "low" => "0.2",
            "medium" => "0.7",
            "high" => "0.9",
            "xhigh" | "max" => "0.99",
            _ => return Err(err("unknown reasoning_effort")),
        }
        .to_owned()
    } else {
        let n = effort
            .as_f64()
            .filter(|n| (0.0..=0.99).contains(n))
            .ok_or("invalid reasoning_effort")?;
        if n == 0.0 {
            "0".into()
        } else {
            n.to_string()
        }
    };
    if let Some(v) = req.get("add_generation_prompt") {
        if !v.is_boolean() && !guard {
            return Err(err("add_generation_prompt must be a boolean"));
        }
    }
    let mut out = String::new();
    if !specs.is_empty() {
        frame(
            &mut out,
            "<|message_system|>tool_declare",
            "<|content_xml|>",
            &stringify(&json!(specs), true, false),
        );
    }
    let effort_frame = |s: &mut String| {
        frame(
            s,
            MARKERS[2].1,
            MARKERS[4].1,
            &format!("Thinking effort level: {num}"),
        )
    };
    let mut emitted = false;
    for m in &messages {
        let role = m["role"].as_str().unwrap();
        if !emitted && role != "system" {
            effort_frame(&mut out);
            emitted = true;
        }
        let mut header = match role {
            "system" => MARKERS[2].1,
            "assistant" => MARKERS[1].1,
            "tool" => MARKERS[3].1,
            _ => MARKERS[0].1,
        }
        .to_owned();
        if role == "tool" {
            if truth(&m["name"]) {
                header.push_str(&py_string(&m["name"]));
            } else if truth(&m["tool_call_id"]) {
                for prev in &messages {
                    if let Some(calls) = prev["calls"].as_array() {
                        for c in calls {
                            if c["id"] == m["tool_call_id"] {
                                header.push_str(&py_string(&c["name"]));
                            }
                        }
                    }
                }
            }
        }
        if let Some(s) = m["reasoning_content"].as_str() {
            frame(&mut out, &header, MARKERS[5].1, s);
        }
        let content = m["content"].as_str().unwrap();
        if !content.is_empty()
            || !(role == "assistant" && (truth(&m["calls"]) || truth(&m["reasoning_content"])))
        {
            frame(&mut out, &header, MARKERS[4].1, content);
        }
        if role == "assistant" {
            if let Some(calls) = m["calls"].as_array() {
                for c in calls {
                    let name = c["name"]
                        .as_str()
                        .ok_or("tool call function name must be a string")?;
                    let mut args = c["args"].as_object().unwrap().iter().collect::<Vec<_>>();
                    args.sort_by_key(|(k, _)| *k);
                    let args = args
                        .iter()
                        .map(|(k, v)| format!("{}:{}", json!(k), stringify(v, false, false)))
                        .collect::<Vec<_>>()
                        .join(",");
                    frame(
                        &mut out,
                        &format!("{}{name}", MARKERS[1].1),
                        MARKERS[8].1,
                        &format!("{{\"name\":{},\"args\":{{{args}}}}}", json!(name)),
                    );
                }
            }
            out.push_str(MARKERS[6].1);
        }
    }
    if !emitted {
        effort_frame(&mut out);
    }
    Ok((out, effort, names))
}
#[derive(Clone, Copy, PartialEq)]
enum State {
    Between,
    Header,
    Thinking,
    Text,
    Tool,
    Discard,
}
pub struct Parser<'a> {
    tok: &'a Tokenizer,
    names: HashSet<String>,
    state: State,
    header: Vec<u32>,
    pending: Vec<u32>,
    tool: Vec<u32>,
    name: String,
    new_segment: bool,
    seen: [bool; 2],
    done: bool,
    finish: &'static str,
}
enum Event {
    Reasoning(String),
    Content(String),
    Tool(Value),
}
impl Event {
    fn into_json(self) -> Value {
        match self {
            Self::Reasoning(s) => json!(["reasoning", s]),
            Self::Content(s) => json!(["content", s]),
            Self::Tool(v) => json!(["tool", v]),
        }
    }
}
impl Parser<'_> {
    fn enter(&mut self, s: State) {
        self.state = s;
        self.new_segment = true;
    }
    fn emit(&mut self, s: String, out: &mut Vec<Event>) {
        let i = if self.state == State::Thinking { 0 } else { 1 };
        let s = if self.new_segment && self.seen[i] {
            format!("\n\n{s}")
        } else {
            s
        };
        self.new_segment = false;
        self.seen[i] = true;
        out.push(if i == 0 {
            Event::Reasoning(s)
        } else {
            Event::Content(s)
        });
    }
    fn push(&mut self, t: u32, out: &mut Vec<Event>) {
        self.pending.push(t);
        let s = self.tok.decode(&self.pending);
        if !s.is_empty() && !s.ends_with('�') {
            self.pending.clear();
            self.emit(s, out);
        }
    }
    fn flush(&mut self, out: &mut Vec<Event>) {
        let s = self.tok.decode(&self.pending).replace('�', "");
        self.pending.clear();
        if !s.is_empty() {
            self.emit(s, out);
        }
    }
    fn finish_tool(&mut self, out: &mut Vec<Event>) {
        let Ok(obj) = serde_json::from_str::<Value>(&self.tok.decode(&self.tool)) else {
            return;
        };
        if !obj.is_object() {
            return;
        }
        let (name, args) = if self.name.is_empty()
            || (obj.get("name").is_some()
                && (obj.get("args").is_some() || obj.get("arguments").is_some()))
        {
            let Some(name) = obj["name"].as_str() else {
                return;
            };
            if !self.name.is_empty() && name != self.name {
                return;
            }
            (name, obj.get("args").unwrap_or(&obj["arguments"]))
        } else {
            (self.name.as_str(), obj.get("arguments").unwrap_or(&obj))
        };
        if !self.names.contains(name) || !args.is_object() {
            return;
        }
        out.push(Event::Tool(json!({"id":format!("call_{}",&uuid::Uuid::new_v4().simple().to_string()[..24]),"type":"function","function":{"name":name,"arguments":stringify(args,false,true)}})));
        self.done = true;
        self.finish = "tool_calls";
    }
    fn feed(&mut self, t: u32) -> Vec<Event> {
        let mut out = Vec::new();
        let [user, model, system, tool, text, thinking, eos, end, tool_json, tool_text] =
            self.tok.special;
        let content = if t == thinking {
            State::Thinking
        } else {
            State::Text
        };
        if self.done {
            return out;
        }
        if [eos, user, system, tool].contains(&t) {
            if matches!(self.state, State::Thinking | State::Text) {
                self.flush(&mut out);
            }
            self.done = true;
            return out;
        }
        match self.state {
            State::Between => {
                if t == model {
                    self.state = State::Header;
                    self.header.clear();
                } else if t == thinking || t == text {
                    self.enter(content);
                } else if t != end {
                    self.enter(State::Text);
                    self.push(t, &mut out);
                }
            }
            State::Header => {
                if t == thinking || t == text {
                    self.enter(content);
                } else if t == tool_json || t == tool_text {
                    self.state = if t == tool_json && !self.names.is_empty() {
                        State::Tool
                    } else {
                        State::Discard
                    };
                    self.tool.clear();
                    self.name = self.tok.decode(&self.header).trim().to_owned();
                } else if t == end {
                    self.state = State::Between;
                } else {
                    self.header.push(t);
                    if self.header.len() > 64 {
                        self.enter(State::Text);
                        for h in std::mem::take(&mut self.header) {
                            self.push(h, &mut out);
                        }
                    }
                }
            }
            State::Thinking | State::Text => {
                if t == end {
                    self.flush(&mut out);
                    self.state = State::Between;
                } else if t == model {
                    self.flush(&mut out);
                    self.state = State::Header;
                    self.header.clear();
                } else if t == text || t == thinking {
                    self.flush(&mut out);
                    self.enter(content);
                } else {
                    self.push(t, &mut out);
                }
            }
            State::Tool | State::Discard => {
                if t == end {
                    if self.state == State::Tool {
                        self.finish_tool(&mut out);
                    }
                    self.state = State::Between;
                } else if t == model {
                    self.state = State::Header;
                    self.header.clear();
                } else if t == text || t == thinking {
                    self.enter(content);
                } else if self.state == State::Tool {
                    self.tool.push(t);
                }
            }
        }
        out
    }
}
// ABI owns opaque handles; all returned strings are allocated by Rust and NUL-terminated.
#[repr(C)]
pub struct Ids {
    data: *mut u32,
    len: usize,
}
#[repr(C)]
pub struct Bytes {
    data: *mut u8,
    len: usize,
}
fn bytes(s: String) -> Bytes {
    let mut b = s.into_bytes();
    let len = b.len();
    b.push(0);
    let data = Box::into_raw(b.into_boxed_slice()) as *mut u8;
    Bytes { data, len }
}
unsafe fn input<'a>(p: *const u8, n: usize) -> Result<&'a str> {
    if n == 0 {
        return Ok("");
    }
    if p.is_null() {
        return Err(err("null input"));
    }
    str::from_utf8(slice::from_raw_parts(p, n)).map_err(|e| e.to_string())
}
unsafe fn set_error(e: *mut Bytes, s: String) {
    if !e.is_null() {
        *e = bytes(s);
    }
}
unsafe fn result<T>(r: Result<T>, out: *mut T, e: *mut Bytes) -> i32 {
    if out.is_null() {
        set_error(e, err("null output"));
        return -1;
    }
    match r {
        Ok(v) => {
            *out = v;
            0
        }
        Err(s) => {
            set_error(e, s);
            -1
        }
    }
}
#[no_mangle]
pub unsafe extern "C" fn kv_tokenizer_open(
    path: *const c_char,
    out: *mut *mut Tokenizer,
    e: *mut Bytes,
) -> i32 {
    if out.is_null() || path.is_null() {
        set_error(e, err("null argument"));
        return -1;
    }
    let r = CStr::from_ptr(path)
        .to_str()
        .map_err(|e| e.to_string())
        .and_then(|p| Tokenizer::load(Path::new(p)))
        .map(|t| Box::into_raw(Box::new(t)));
    result(r, out, e)
}
#[no_mangle]
pub unsafe extern "C" fn kv_tokenizer_free(t: *mut Tokenizer) {
    if !t.is_null() {
        drop(Box::from_raw(t));
    }
}
#[no_mangle]
pub unsafe extern "C" fn kv_tokenizer_bytes_free(b: Bytes) {
    if !b.data.is_null() {
        drop(Box::from_raw(ptr::slice_from_raw_parts_mut(
            b.data,
            b.len + 1,
        )));
    }
}
#[no_mangle]
pub unsafe extern "C" fn kv_tokenizer_ids_free(b: Ids) {
    if !b.data.is_null() {
        drop(Box::from_raw(ptr::slice_from_raw_parts_mut(b.data, b.len)));
    }
}
fn ids(v: Vec<u32>) -> Ids {
    let len = v.len();
    Ids {
        data: Box::into_raw(v.into_boxed_slice()) as *mut u32,
        len,
    }
}
#[no_mangle]
pub unsafe extern "C" fn kv_tokenizer_encode(
    t: *const Tokenizer,
    p: *const u8,
    n: usize,
    _add_special: bool,
    out: *mut Ids,
    e: *mut Bytes,
) -> i32 {
    result(
        t.as_ref()
            .ok_or(err("null tokenizer"))
            .and_then(|t| t.encode(input(p, n)?))
            .map(ids),
        out,
        e,
    )
}
#[no_mangle]
pub unsafe extern "C" fn kv_tokenizer_decode(
    t: *const Tokenizer,
    p: *const u32,
    n: usize,
    out: *mut Bytes,
    e: *mut Bytes,
) -> i32 {
    result(
        t.as_ref().ok_or(err("null tokenizer")).and_then(|t| {
            if n != 0 && p.is_null() {
                return Err(err("null IDs"));
            }
            Ok(bytes(t.decode(if n == 0 {
                &[]
            } else {
                slice::from_raw_parts(p, n)
            })))
        }),
        out,
        e,
    )
}
#[no_mangle]
pub unsafe extern "C" fn kv_tokenizer_special(
    t: *const Tokenizer,
    out: *mut Bytes,
    e: *mut Bytes,
) -> i32 {
    result(
        t.as_ref().ok_or(err("null tokenizer")).map(|t| {
            bytes(
                MARKERS
                    .iter()
                    .enumerate()
                    .map(|(i, (k, _))| (k.to_string(), json!(t.special[i])))
                    .collect::<serde_json::Map<_, _>>()
                    .into_iter()
                    .collect::<Value>()
                    .to_string(),
            )
        }),
        out,
        e,
    )
}
#[no_mangle]
pub unsafe extern "C" fn kv_tokenizer_chat(
    t: *const Tokenizer,
    p: *const u8,
    n: usize,
    prepare: bool,
    repeat_guard: bool,
    default_effort: *const c_char,
    out: *mut Bytes,
    e: *mut Bytes,
) -> i32 {
    let r = (|| {
        let t = t.as_ref().ok_or("null tokenizer")?;
        let req: Value = serde_json::from_str(input(p, n)?).map_err(|e| e.to_string())?;
        let default = if default_effort.is_null() {
            "medium"
        } else {
            CStr::from_ptr(default_effort)
                .to_str()
                .map_err(|e| e.to_string())?
        };
        let mut req = req;
        if prepare && req.is_object() {
            req["add_generation_prompt"] = json!(true);
        }
        let (text, effort, names) = render(&req, default, prepare && repeat_guard)?;
        if prepare {
            let ids = t.encode(&text)?;
            Ok(bytes(
                json!({"ids":ids,"effort":effort,"tool_names":names}).to_string(),
            ))
        } else {
            Ok(bytes(text))
        }
    })();
    result(r, out, e)
}
#[no_mangle]
pub unsafe extern "C" fn kv_tokenizer_parser_open(
    t: *const Tokenizer,
    p: *const u8,
    n: usize,
    out: *mut *mut Parser<'static>,
    e: *mut Bytes,
) -> i32 {
    let r = (|| {
        let tok = t.as_ref().ok_or("null tokenizer")?;
        let names: HashSet<String> =
            serde_json::from_str(input(p, n)?).map_err(|e| e.to_string())?;
        Ok(Box::into_raw(Box::new(Parser {
            tok,
            names,
            state: State::Between,
            header: vec![],
            pending: vec![],
            tool: vec![],
            name: String::new(),
            new_segment: false,
            seen: [false; 2],
            done: false,
            finish: "stop",
        })))
    })();
    result(r, out, e)
}
#[no_mangle]
pub unsafe extern "C" fn kv_tokenizer_parser_free(p: *mut Parser<'static>) {
    if !p.is_null() {
        drop(Box::from_raw(p));
    }
}
#[no_mangle]
pub unsafe extern "C" fn kv_tokenizer_parser_feed(
    p: *mut Parser<'static>,
    token: u32,
    out: *mut Bytes,
    e: *mut Bytes,
) -> i32 {
    result(
        p.as_mut().ok_or(err("null parser")).map(|p| {
            let events: Vec<_> = p.feed(token).into_iter().map(Event::into_json).collect();
            bytes(json!({"events":events,"done":p.done,"finish":p.finish}).to_string())
        }),
        out,
        e,
    )
}
#[no_mangle]
pub unsafe extern "C" fn kv_tokenizer_parser_close(
    p: *mut Parser<'static>,
    out: *mut Bytes,
    e: *mut Bytes,
) -> i32 {
    result(
        p.as_mut().ok_or(err("null parser")).map(|p| {
            let mut events = Vec::new();
            if matches!(p.state, State::Thinking | State::Text) {
                p.flush(&mut events);
            }
            let events: Vec<_> = events.into_iter().map(Event::into_json).collect();
            bytes(json!({"events":events,"done":p.done,"finish":p.finish}).to_string())
        }),
        out,
        e,
    )
}

// Text payloads are borrowed UTF-8; only tool events need a JSON object.
type EventCallback = unsafe extern "C" fn(*mut std::ffi::c_void, u32, *const u8, usize);
unsafe fn dispatch_events(
    p: &Parser<'_>,
    events: Vec<Event>,
    callback: EventCallback,
    context: *mut std::ffi::c_void,
    done: *mut bool,
    tool_calls: *mut bool,
) {
    for event in events {
        let (kind, payload) = match event {
            Event::Reasoning(s) => (0, s),
            Event::Content(s) => (1, s),
            Event::Tool(v) => (2, v.to_string()),
        };
        callback(context, kind, payload.as_ptr(), payload.len());
    }
    *done = p.done;
    *tool_calls = p.finish == "tool_calls";
}
#[no_mangle]
pub unsafe extern "C" fn kv_tokenizer_parser_feed_events(
    p: *mut Parser<'static>,
    token: u32,
    callback: Option<EventCallback>,
    context: *mut std::ffi::c_void,
    done: *mut bool,
    tool_calls: *mut bool,
) -> i32 {
    let (Some(p), Some(callback)) = (p.as_mut(), callback) else {
        return -1;
    };
    if done.is_null() || tool_calls.is_null() {
        return -1;
    }
    let events = p.feed(token);
    dispatch_events(p, events, callback, context, done, tool_calls);
    0
}
#[no_mangle]
pub unsafe extern "C" fn kv_tokenizer_parser_close_events(
    p: *mut Parser<'static>,
    callback: Option<EventCallback>,
    context: *mut std::ffi::c_void,
    done: *mut bool,
    tool_calls: *mut bool,
) -> i32 {
    let (Some(p), Some(callback)) = (p.as_mut(), callback) else {
        return -1;
    };
    if done.is_null() || tool_calls.is_null() {
        return -1;
    }
    let mut events = Vec::new();
    if matches!(p.state, State::Thinking | State::Text) {
        p.flush(&mut events);
    }
    dispatch_events(p, events, callback, context, done, tool_calls);
    0
}
