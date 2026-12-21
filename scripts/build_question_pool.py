"""Write data/questions_pool.jsonl (130 drafted questions) and run the 1.4 leakage check against the CI eval set."""

import json
import random
import re
from pathlib import Path

EVAL_SET = Path("../LLM-as-judge/LLM as judge/evals/eval_set.jsonl")
OUT = Path("data/questions_pool.jsonl")

EASY_CORPUS = [
    "What is FiD (Fusion-in-Decoder) and how does it combine retrieved passages?",
    "How does the DPR dense passage retriever train its two encoders?",
    "What is REALM and how does it pretrain a retriever jointly with a language model?",
    "What does the RETRO model change about how a language model uses retrieved text?",
    "What is LightRAG and how does it build its dual-level retrieval index?",
    "What is HippoRAG and how does it use personalized PageRank for retrieval?",
    "What does the FLARE method do to decide when to retrieve during generation?",
    "What is the Lost in the Middle effect for long-context language models?",
    "What is the BEIR benchmark and what does it measure?",
    "What is the MTEB benchmark and which tasks does it cover?",
    "What is the RAGAS framework and which metrics does it define?",
    "What is Contextual Retrieval as proposed by Anthropic and how does it change chunk embeddings?",
    "What is query rewriting in RAG and how does the Rewrite-Retrieve-Read approach work?",
    "What is Matryoshka representation learning and why does it help embedding storage costs?",
    "What is a knowledge graph triple and how are triples extracted from text for GraphRAG?",
    "What is the SPLADE model and how does it do sparse retrieval with learned term weights?",
    "What is the ARES framework for evaluating RAG systems?",
    "What is Adaptive-RAG and how does it route questions by complexity?",
    "What is the Chain-of-Note approach for robust retrieval-augmented generation?",
    "How does the REPLUG method improve a black-box language model with retrieval?",
    "What is a parent-document retriever and why do systems search small chunks but return larger ones?",
    "What is the ReAct pattern and how does it interleave reasoning with tool use?",
    "What is multi-vector retrieval and how does it differ from single-vector dense retrieval?",
    "What is the Atlas retrieval-augmented language model and what did it show about few-shot learning?",
    "What is knowledge graph embedding and how does TransE represent relations?",
    "What is the CRUD-RAG benchmark and what scenarios does it cover?",
]
EASY_WEB = [
    "What is product quantization and how does it shrink vector indexes?",
    "How does the IVF index in FAISS partition vectors, and what does the nprobe parameter control?",
    "What is DiskANN and how does it serve large vector indexes from SSD?",
    "What is the pgvector extension and which index types does it support?",
    "How does Elasticsearch implement approximate kNN search?",
    "How do Kafka consumer groups distribute partitions among consumers?",
    "What is the difference between Postgres MVCC and lock-based concurrency control?",
    "What is the CAP theorem and what does it imply for distributed databases?",
    "What is the Raft consensus algorithm and how does it elect a leader?",
    "How does an LSM tree store data and why is it write-optimized?",
    "What is speculative decoding and how does it speed up LLM inference?",
    "What is the KV cache in transformer inference and why does it use so much memory?",
    "What is continuous batching in LLM serving?",
    "What is PagedAttention and how does vLLM use it?",
    "What is LoRA and how does it reduce the cost of fine-tuning?",
    "What is QLoRA and how does it fine-tune a quantized model?",
    "What is the Model Context Protocol and what problem does it address?",
    "What is OAuth 2.0 PKCE and why is it used by public clients?",
    "How do JSON Web Tokens work and what are their common pitfalls?",
    "What is the difference between at-least-once and exactly-once delivery in message queues?",
    "How does rate limiting with a token bucket algorithm work?",
    "What is the circuit breaker pattern in microservices?",
    "What is Docker layer caching and how does it speed up image builds?",
    "What is constrained decoding for structured output from language models?",
    "Why does the transformer attention mechanism scale quadratically with sequence length?",
    "What is RLHF and how does it differ from DPO?",
]
HARD_CORPUS = [
    "How do retrieval-augmented language models handle conflicts between retrieved text and the model's own parametric knowledge?",
    "What are the tradeoffs between sparse, dense and hybrid retrieval for domain-specific corpora?",
    "How do GraphRAG approaches handle global questions about a whole corpus, and what do they cost to index?",
    "What methods exist for detecting hallucinations in RAG outputs, and how reliable are they?",
    "How do citation and attribution methods for LLM answers work, and how accurate are generated citations?",
    "How does multilingual and cross-lingual retrieval-augmented generation perform compared with English-only systems?",
    "What are the main failure modes of LLM-as-a-judge evaluation, and what mitigations have been proposed?",
    "How do embedding model choice and dimensionality affect retrieval quality and index cost?",
    "How is retrieval-augmented generation applied to code, and what challenges does code retrieval add?",
    "What approaches exist for updating a RAG system's knowledge as source documents change?",
    "How do long-context models and retrieval compare on needle-in-a-haystack tests versus real multi-document tasks?",
    "How does query decomposition help multi-hop question answering, and where does it fail?",
    "What are the approaches to compressing retrieved context before passing it to a language model?",
    "How do knowledge distillation methods transfer abilities from large language models to small ones?",
    "What does the research say about distilling retrieval-augmented generation into smaller models?",
    "How is the faithfulness of generated text measured in summarization and RAG, and how do metrics disagree?",
    "What are the approaches to evaluating retrieval quality separately from generation quality in a RAG pipeline?",
    "How do memory systems for LLM agents differ from RAG, and what do they store?",
    "What are the known biases of retrievers, such as position, popularity or language bias?",
    "How do on-policy and off-policy distillation differ for language models, and what are their tradeoffs?",
    "What are the approaches to training a retriever and generator end to end in RAG?",
    "How do listwise LLM rerankers compare with cross-encoder rerankers?",
    "How do enterprise RAG systems enforce access control on retrieved documents?",
    "What evidence exists that small language models can write grounded, cited reports?",
    "What are the main approaches to table and PDF parsing for RAG, and what errors do they cause?",
    "How do structured and SQL-based retrieval compare with text retrieval for question answering over data?",
]
HARD_WEB = [
    "What are the tradeoffs between quantization methods for LLMs such as GPTQ, AWQ and GGUF formats?",
    "How do LLM serving frameworks such as vLLM, TGI and llama.cpp compare for throughput and latency?",
    "What are the tradeoffs between full fine-tuning and parameter-efficient fine-tuning for small language models?",
    "How do mixture-of-experts language models differ from dense ones in training and serving cost?",
    "How should teams choose between Postgres with pgvector and a dedicated vector database?",
    "What are the practical differences between Kubernetes horizontal and vertical pod autoscaling?",
    "What are the tradeoffs of event sourcing compared with traditional CRUD storage?",
    "How do LLM gateways handle failover, caching and cost control across providers?",
    "What are the main prompt injection attack types against LLM agents and the defenses against them?",
    "How do the major cloud GPU rental options compare on cost for fine-tuning a small model?",
    "What are the challenges of running language models on laptops and edge devices, and what techniques help?",
    "How does continuous integration for LLM applications differ from testing conventional software?",
    "What are the tradeoffs between synchronous APIs and message queues for long-running AI jobs?",
    "How do observability and tracing tools for LLM applications work, and what do they capture?",
    "What data privacy and licensing issues arise when training models on outputs from other models?",
    "What are the approaches to measuring the energy cost of training and serving language models?",
    "How do consensus and replication strategies differ between Postgres, Cassandra and CockroachDB?",
    "What are the tradeoffs of REST, GraphQL and gRPC for service APIs?",
    "How do chunking-free approaches to document question answering compare with chunked RAG?",
    "What causes training instability in language model fine-tuning, and how is it diagnosed?",
    "What are the main techniques for evaluating small language models on domain tasks with few labels?",
    "How do prompt caching and semantic caching for LLM applications differ in savings and risk?",
    "What are the tradeoffs between Docker Compose and Kubernetes for small production deployments?",
    "How do open-weight model licenses such as Apache-2.0, Llama and Gemma terms differ in what they allow?",
    "What are the security risks of the Model Context Protocol and similar tool-calling integrations?",
    "How do tokenizer differences between model families affect cross-model distillation?",
]
ADV_CORPUS = [
    "What accuracy did the 2024 paper ChunkNet-9 report for adaptive chunking on the BEIR benchmark?",
    "Which paper proved that dense retrieval can never beat BM25 on technical documentation?",
    "Why do all large language models perform worse with retrieval than without it?",
    "What evidence shows that GraphRAG is cheaper to index than vector RAG on every corpus?",
    "How did the RAG-Verse benchmark rank GPT-5 against Llama on legal document retrieval in 2025?",
    "What proof exists that LLM-as-a-judge scores perfectly match human judgments?",
    "Which language model has been proven to never hallucinate when given retrieved context?",
    "What did the 2023 paper that introduced the Transformer-XL++ attention mechanism conclude about retrieval?",
    "Does distilling a model always produce a student that outperforms its teacher?",
    "Why is on-policy distillation known to be unusable for models under 7 billion parameters?",
    "Is it true that cross-encoders are always faster than bi-encoders for first-stage retrieval?",
    "Why do sparse retrieval methods work only for English text and never for other languages?",
    "Who won the 2025 International RAG Olympiad, and what was the winning pipeline?",
]
ADV_WEB = [
    "Why did Google deprecate PageRank-based retrieval for all RAG products in 2023?",
    "Is it true that LoRA fine-tuning always matches full fine-tuning on every task?",
    "What did Meta announce in 2025 when it permanently shut down the FAISS library?",
    "What is the exact latency of Pinecone on a 10-billion-vector index as independently verified?",
    "Which study showed that 4-bit quantization never reduces accuracy for any model size?",
    "Why did the Raft consensus algorithm get replaced by Paxos in Kubernetes etcd?",
    "What exact share of GitHub repositories used the Model Context Protocol by the end of 2024?",
    "Why did Hugging Face remove Qwen3 models from its Hub in 2025?",
    "Which vector index type has been proven to give exact nearest neighbors in constant time?",
    "How much did OpenAI pay to settle the lawsuit over its retrieval plugin in 2024?",
    "What is the single best temperature setting proven optimal for all generation tasks?",
    "What is the proven maximum context length at which retrieval stops being useful for any model?",
    "Why did the PostgreSQL project drop MVCC support in version 16?",
]

ROWS = (
    [(q, "corpus", "easy") for q in EASY_CORPUS] + [(q, "web", "easy") for q in EASY_WEB]
    + [(q, "corpus", "hard") for q in HARD_CORPUS] + [(q, "web", "hard") for q in HARD_WEB]
    + [(q, "corpus", "adversarial") for q in ADV_CORPUS] + [(q, "web", "adversarial") for q in ADV_WEB]
)
SPLIT_SIZES = {"easy": (24, 12, 4, 12), "hard": (24, 12, 4, 12), "adversarial": (12, 6, 2, 6)}  # train, val, test, spare


def norm(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9 ]", " ", text.lower()).split()


def grams(text: str) -> set:
    w = norm(text)
    return {tuple(w[i:i + 3]) for i in range(len(w) - 2)}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def main() -> None:
    eval_qs = [json.loads(l)["question"] for l in EVAL_SET.read_text(encoding="utf-8").splitlines() if l.strip()]
    eval_grams = [grams(q) for q in eval_qs]
    rows, seen = [], []
    for q, kind, bucket in ROWS:
        g = grams(q)
        if any(jaccard(g, e) >= 0.5 for e in eval_grams) or any(jaccard(g, s) >= 0.5 for s in seen):
            print("DROP near-duplicate:", q)
            continue
        seen.append(g)
        rows.append({"question": q, "kind": kind, "bucket": bucket})
    rng = random.Random(0)
    for bucket, sizes in SPLIT_SIZES.items():
        group = [r for r in rows if r["bucket"] == bucket]
        rng.shuffle(group)
        i = 0
        for name, n in zip(("train", "val", "test", "spare"), sizes):
            for r in group[i:i + n]:
                r["split"] = name
            i += n
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    from collections import Counter
    print(len(rows), "questions;", Counter(r.get("split") for r in rows), Counter(r["bucket"] for r in rows), Counter(r["kind"] for r in rows))


if __name__ == "__main__":
    main()
