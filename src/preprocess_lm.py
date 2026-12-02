from __future__ import annotations
import csv, hashlib, math, re, unicodedata
from collections import Counter
from pathlib import Path

TOKEN_RE = re.compile(
    r"https?://[^\s]+|[#@][A-Za-zА-Яа-яЁё0-9_]+|"
    r"[A-Za-zА-Яа-яЁё]+(?:[-'][A-Za-zА-Яа-яЁё]+)*|"
    r"\d+(?:[.,]\d+)*|[^\w\s]",
    re.UNICODE | re.IGNORECASE
)
STOPWORDS_RU = {"и","в","на","с","к","по","из","для","что","это","а","но","ли","не","перед"}
MOJIBAKE_MARKERS = ("Ð","Ñ","Ã","Â")

def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def codepoint_rows(text: str):
    rows=[]
    for i,ch in enumerate(text):
        rows.append({
            "index":i,
            "char":ch,
            "codepoint":f"U+{ord(ch):04X}",
            "name":unicodedata.name(ch,"<UNNAMED>"),
            "category":unicodedata.category(ch),
            "combining":unicodedata.combining(ch),
        })
    return rows

def approx_grapheme_count(text: str) -> int:
    if not text:
        return 0
    count=0
    prev_zwj=False
    for ch in text:
        if unicodedata.combining(ch):
            continue
        if ch=="\u200D":
            prev_zwj=True
            continue
        if prev_zwj:
            prev_zwj=False
            continue
        count += 1
    return count

def unicode_diagnostics(text: str):
    nfc=unicodedata.normalize("NFC",text)
    nfd=unicodedata.normalize("NFD",text)
    return {
        "raw_sha256":sha256_text(text),
        "codepoint_count":len(text),
        "approx_grapheme_count":approx_grapheme_count(text),
        "nfc_changed":text!=nfc,
        "nfd_changed":text!=nfd,
        "contains_combining":any(unicodedata.combining(ch) for ch in text),
        "contains_nbsp":"\u00A0" in text,
        "contains_zwsp":"\u200B" in text,
        "contains_zwj":"\u200D" in text,
        "contains_variation_selector":any(0xFE00 <= ord(ch) <= 0xFE0F for ch in text),
        "looks_mojibake":any(m in text for m in MOJIBAKE_MARKERS),
        "nfc_text":nfc,
    }

def normalize_conservative(text: str) -> str:
    text=unicodedata.normalize("NFC",text)
    text=text.replace("\u00A0"," ")
    text=text.replace("\u200B"," ")
    text=text.replace("\uFEFF","")
    text=re.sub(r"\s+"," ",text).strip()
    return text

def normalize_buggy_demo(text: str) -> str:
    text="".join(ch for ch in text if not unicodedata.combining(ch))
    return unicodedata.normalize("NFC",text)

def tokenize_reference(text: str):
    return TOKEN_RE.findall(text)

def token_is_word(tok: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-zА-Яа-яЁё]+(?:[-'][A-Za-zА-Яа-яЁё]+)*",tok))

def preprocess(text: str, pipeline: str="conservative"):
    norm=normalize_conservative(text)
    tokens=tokenize_reference(norm)
    if pipeline=="conservative":
        return tokens
    if pipeline=="lexical":
        return [t.lower() for t in tokens]
    if pipeline=="aggressive":
        out=[]
        for t in tokens:
            tl=t.lower()
            if token_is_word(tl) and tl in STOPWORDS_RU:
                continue
            if re.fullmatch(r"[^\w\s]",tl,re.UNICODE):
                continue
            out.append(tl)
        return out
    raise ValueError(f"Unknown pipeline: {pipeline}")

def sentence_tokens(text: str):
    toks=[t.lower() for t in preprocess(text,"conservative") if token_is_word(t)]
    return ["<s>"]+toks+["</s>"]

class NgramLM:
    def __init__(self,n=2,alpha=0.1):
        if isinstance(n,bool) or not isinstance(n,int) or n<1:
            raise ValueError("n must be an integer >=1")
        if isinstance(alpha,bool) or not isinstance(alpha,(int,float)) or not math.isfinite(alpha) or alpha<0:
            raise ValueError("alpha must be finite and >=0")
        self.n=n
        self.alpha=alpha
        self.ngram_counts=Counter()
        self.context_counts=Counter()
        self.vocab=set()
        self.trained=False

    def fit(self,sentences):
        self.ngram_counts.clear()
        self.context_counts.clear()
        self.vocab.clear()
        self.trained=False
        seqs=[sentence_tokens(s) for s in sentences]
        if not seqs:
            raise ValueError("Training corpus is empty: provide at least one sentence")
        self.vocab={tok for seq in seqs for tok in seq if tok!="<s>"}
        self.vocab.add("<UNK>")
        for seq in seqs:
            for i in range(1,len(seq)):
                target=seq[i]
                start=max(0,i-(self.n-1))
                context=tuple(seq[start:i])
                if len(context)<self.n-1:
                    context=tuple(["<s>"]*(self.n-1-len(context)))+context
                self.ngram_counts[(context,target)] += 1
                self.context_counts[context] += 1
        self.trained=True
        return self

    def _map(self,tok):
        return tok if tok in self.vocab else "<UNK>"

    def prob(self,target,context):
        if not self.trained: raise RuntimeError("fit first")
        target=self._map(target)
        context=tuple(self._map(t) if t!="<s>" else t for t in context)
        if len(context)<self.n-1:
            context=tuple(["<s>"]*(self.n-1-len(context)))+context
        if len(context)>self.n-1:
            context=context[-(self.n-1):] if self.n>1 else tuple()
        num=self.ngram_counts[(context,target)]
        den=self.context_counts[context]
        V=len(self.vocab)
        if self.alpha==0:
            return 0.0 if den==0 or num==0 else num/den
        return (num+self.alpha)/(den+self.alpha*V)

    def evaluate(self,sentences):
        total_log2=0.0
        predicted=0
        zero_events=0
        for s in sentences:
            seq=sentence_tokens(s)
            for i in range(1,len(seq)):
                target=seq[i]
                start=max(0,i-(self.n-1))
                context=tuple(seq[start:i])
                if len(context)<self.n-1:
                    context=tuple(["<s>"]*(self.n-1-len(context)))+context
                p=self.prob(target,context)
                predicted += 1
                if p<=0:
                    zero_events += 1
                else:
                    total_log2 += -math.log2(p)
        if zero_events:
            return {"tokens":predicted,"zero_events":zero_events,
                    "cross_entropy":math.inf,"perplexity":math.inf}
        ce=total_log2/predicted if predicted else math.nan
        return {"tokens":predicted,"zero_events":0,
                "cross_entropy":ce,"perplexity":2**ce}

def read_csv(path: Path):
    required_by_name = {
        "homework_cases.csv": {"case_id", "case_type", "text", "expected_behavior", "decision", "note"},
        "transfer_texts.csv": {"text_id", "text", "note"},
        "mixed_texts.csv": {"text_id", "source_type", "source", "license", "text"},
        "lm_sentences.csv": {"text", "split"},
    }
    with path.open(encoding="utf-8",newline="") as f:
        reader=csv.DictReader(f)
        fields=reader.fieldnames or []
        required=required_by_name.get(path.name,set())
        if len(fields)!=len(set(fields)) or not required.issubset(fields):
            raise ValueError(f"Invalid CSV columns in {path.name}")
        rows=list(reader)
    id_field="case_id" if "case_id" in fields else "text_id" if "text_id" in fields else None
    seen=set()
    for index,row in enumerate(rows,start=2):
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"Malformed CSV row {index} in {path.name}")
        if id_field:
            identifier=row[id_field].strip()
            if not identifier:
                raise ValueError(f"Blank {id_field} at row {index}")
            if identifier in seen:
                raise ValueError(f"Duplicate {id_field} at row {index}")
            seen.add(identifier)
    return rows
