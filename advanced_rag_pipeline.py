"""
Advanced RAG Pipeline — annotated, runnable Python version
==========================================================

This is a cleaned-up, fully-commented rewrite of the Jupyter notebook export
`L1-Advanced_RAG_Pipeline.py` (DeepLearning.AI: "Building and Evaluating
Advanced RAG Applications", Lesson 1).

The original notebook hid all the interesting retrieval logic inside a course
`utils.py` file. Here, those helpers are INLINED and commented so you can see
exactly how each technique works. Nothing is hidden.

------------------------------------------------------------------------------
WHAT IS RAG (a quick bridge from Data Engineering)
------------------------------------------------------------------------------
RAG = Retrieval-Augmented Generation. Think of it as an ETL + lookup join, but
for an LLM:

  1. INGEST   : read source documents (like a batch load from a source system).
  2. CHUNK    : split text into smaller pieces (like partitioning a big table).
  3. EMBED    : turn each chunk into a vector — a numeric fingerprint of meaning
                (like computing a hash/feature column, but the "distance"
                between vectors means semantic similarity).
  4. INDEX    : store vectors in a vector store (like loading into a queryable
                table with an index on the embedding column).
  5. RETRIEVE : at query time, embed the question and find the nearest chunks
                (a similarity "join" between the question and the corpus).
  6. GENERATE : stuff those chunks into the LLM prompt as context, so the model
                answers FROM YOUR DATA instead of from its memory.

The "Advanced" part of this lesson is improving step 5 (retrieval) with two
techniques — Sentence-Window retrieval and Auto-Merging retrieval — and then
MEASURING whether they actually help, using TruLens (the RAG Triad: Answer
Relevance, Context Relevance, Groundedness).

------------------------------------------------------------------------------
PREREQUISITES TO ACTUALLY RUN THIS
------------------------------------------------------------------------------
This script targets the OLD LlamaIndex 0.9.x API used by the course, but the
LLM has been switched from OpenAI to GROQ (model: openai/gpt-oss-120b). To run:

    pip install "llama-index==0.9.x" trulens-eval openai python-dotenv \
                torch sentence-transformers

(Note: we do NOT need the `groq` package. Groq speaks the OpenAI API, so the
plain `openai` SDK is all that's required — see configure_groq() below.)

You also need, in this same folder:
  - A `.env` file containing:    GROQ_API_KEY=gsk_...
  - The source PDF:              eBook-How-to-Build-a-Career-in-AI.pdf
  - (optional) eval_questions.txt with one evaluation question per line.

IMPORTANT: Embeddings stay LOCAL (BAAI/bge-small-en-v1.5). Groq only serves
chat LLMs, not embedding models, so the local embedder is required, not optional.

If those files are missing the script will tell you what's missing and stop
gracefully, so you can still READ it top-to-bottom to learn.

NOTE: the LlamaIndex API changed a lot after 0.9.x (it became `llama_index.core`
+ separate packages). The CONCEPTS below are identical across versions; only the
import paths differ. This file keeps the 0.9.x imports to match the course.
"""

import os

# ---- Third-party imports -----------------------------------------------------
# Wrapped so that a missing dependency gives a friendly message instead of a
# raw traceback the first time you read/run this.
try:
    from dotenv import load_dotenv, find_dotenv

    # LlamaIndex 0.9.x import surface
    from llama_index import (
        SimpleDirectoryReader,
        Document,
        VectorStoreIndex,
        ServiceContext,
        StorageContext,
        load_index_from_storage,
    )
    # OpenAILike is the right class for any OpenAI-compatible endpoint (Groq,
    # Together, vLLM, etc.). Unlike the plain OpenAI class, it does NOT reject
    # model names it doesn't recognize, so "openai/gpt-oss-120b" is accepted.
    from llama_index.llms import OpenAILike

    # Node parsers turn raw documents into "nodes" (chunks + metadata).
    from llama_index.node_parser import (
        SentenceWindowNodeParser,
        HierarchicalNodeParser,
        get_leaf_nodes,
    )

    # Post-processors run AFTER retrieval but BEFORE the LLM sees the context.
    from llama_index.indices.postprocessor import (
        MetadataReplacementPostProcessor,
        SentenceTransformerRerank,
    )
    from llama_index.retrievers import AutoMergingRetriever
    from llama_index.query_engine import RetrieverQueryEngine
except ImportError as e:
    raise SystemExit(
        f"\nMissing a dependency: {e}\n"
        "Install the course stack first (see the docstring at the top):\n"
        '    pip install "llama-index==0.9.x" trulens-eval openai python-dotenv '
        "torch sentence-transformers\n"
    )


# ==============================================================================
# CONNECTION — point the OpenAI SDK at Groq (the one place we switch providers)
# ==============================================================================
# Groq's OpenAI-compatible endpoint. Every OpenAI-based library that reads the
# OPENAI_BASE_URL / OPENAI_API_KEY env vars will now route to Groq instead.
GROQ_API_BASE = "https://api.groq.com/openai/v1"


# ==============================================================================
# 0. CONFIGURATION
# ==============================================================================
# Centralize the "magic strings/numbers" so they're easy to find and tweak.

PDF_PATH = "./eBook-How-to-Build-a-Career-in-AI.pdf"
EVAL_QUESTIONS_PATH = "eval_questions.txt"

# A LOCAL embedding model (runs on your machine, no API cost). The "local:"
# prefix tells LlamaIndex to download/use a HuggingFace model instead of an
# OpenAI embedding endpoint.
EMBED_MODEL = "local:BAAI/bge-small-en-v1.5"

# The LLM that writes the final answer — now served by Groq.
# temperature=0.1 keeps answers nearly deterministic (good for evaluation).
LLM_MODEL = "openai/gpt-oss-120b"
LLM_TEMPERATURE = 0.1


def configure_groq():
    """Load GROQ_API_KEY from .env and trick every OpenAI-based library here
    into talking to Groq instead of OpenAI.

    The openai SDK reads OPENAI_API_KEY and OPENAI_BASE_URL from the environment
    automatically. By setting those to Groq's key + URL, both LlamaIndex's LLM
    and TruLens's judge route to Groq with zero further changes.

    DE analogy: like changing one JDBC connection string + credentials and
    having every dbt model repoint to the new warehouse, no model edits needed.
    """
    load_dotenv(find_dotenv())
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise SystemExit(
            "GROQ_API_KEY not found. Create a `.env` file in this folder with:\n"
            "    GROQ_API_KEY=gsk_...\n"
        )
    # Feed the Groq key/URL into the OpenAI SDK's standard env vars.
    os.environ["OPENAI_API_KEY"] = api_key
    os.environ["OPENAI_BASE_URL"] = GROQ_API_BASE   # name used by newer openai SDK
    os.environ["OPENAI_API_BASE"] = GROQ_API_BASE   # name used by older openai SDK
    return api_key


# ==============================================================================
# 1. LOAD DOCUMENTS  (the "ingest" step)
# ==============================================================================
def load_documents():
    """Read the source PDF into a list of LlamaIndex `Document` objects.

    SimpleDirectoryReader loads one Document per page by default, so a PDF
    becomes many small Documents. We then concatenate them into ONE Document so
    that chunking decisions are made over the whole text rather than per page
    (page boundaries are arbitrary and shouldn't define our chunks).
    """
    if not os.path.exists(PDF_PATH):
        raise SystemExit(f"Source PDF not found: {PDF_PATH}")

    page_documents = SimpleDirectoryReader(input_files=[PDF_PATH]).load_data()

    print(f"Loaded {len(page_documents)} page-level Document objects.")
    print(f"Type of first element: {type(page_documents[0])}\n")

    # Join every page's text into a single Document.
    full_document = Document(text="\n\n".join(d.text for d in page_documents))
    return full_document


# ==============================================================================
# 2. BASIC RAG PIPELINE  (the baseline to beat)
# ==============================================================================
def build_basic_query_engine(document, llm):
    """The simplest possible RAG setup.

    Steps:
      - ServiceContext bundles the LLM + embedding model into one config object.
      - VectorStoreIndex.from_documents() does CHUNK + EMBED + INDEX in one call,
        using default chunking (~1024-token chunks).
      - as_query_engine() wires up RETRIEVE + GENERATE.
    """
    service_context = ServiceContext.from_defaults(
        llm=llm, embed_model=EMBED_MODEL
    )
    index = VectorStoreIndex.from_documents(
        [document], service_context=service_context
    )
    # The query engine: embeds the question, finds top-k similar chunks,
    # and asks the LLM to answer using them as context.
    return index.as_query_engine()


# ==============================================================================
# 3. ADVANCED TECHNIQUE #1 — SENTENCE-WINDOW RETRIEVAL
# ==============================================================================
# Problem with basic RAG: if you embed big chunks, retrieval is fuzzy; if you
# embed tiny chunks, retrieval is precise but the LLM gets too little context.
#
# Sentence-Window fix:
#   - EMBED at the single-SENTENCE level (precise matching).
#   - But at answer time, REPLACE each matched sentence with a WINDOW of the
#     surrounding sentences (e.g. 3 before + 3 after) so the LLM gets full
#     context. Best of both worlds: precise retrieval, rich context.
#
# These two functions are what the course hid inside utils.py.
# ------------------------------------------------------------------------------
def build_sentence_window_index(
    document, llm, embed_model=EMBED_MODEL, save_dir="sentence_index"
):
    """Build (or load from disk) a sentence-window vector index."""
    # window_size=3 -> store 3 sentences on each side as "window" metadata.
    node_parser = SentenceWindowNodeParser.from_defaults(
        window_size=3,
        window_metadata_key="window",
        original_text_metadata_key="original_text",
    )
    sentence_context = ServiceContext.from_defaults(
        llm=llm,
        embed_model=embed_model,
        node_parser=node_parser,  # <- the special chunking lives here
    )

    # Persist the index so we don't re-embed every run (embedding is the slow,
    # expensive part — like caching a materialized view).
    if not os.path.exists(save_dir):
        sentence_index = VectorStoreIndex.from_documents(
            [document], service_context=sentence_context
        )
        sentence_index.storage_context.persist(persist_dir=save_dir)
    else:
        sentence_index = load_index_from_storage(
            StorageContext.from_defaults(persist_dir=save_dir),
            service_context=sentence_context,
        )
    return sentence_index


def get_sentence_window_query_engine(
    sentence_index, similarity_top_k=6, rerank_top_n=2
):
    """Query engine with the two post-processors that make this technique work.

      1. MetadataReplacementPostProcessor: swaps each retrieved single sentence
         for its stored "window" of neighbouring sentences (the context boost).
      2. SentenceTransformerRerank: re-scores the top_k retrieved windows with a
         more accurate (but slower) cross-encoder model, then keeps only the
         best `rerank_top_n`. DE analogy: a cheap first-pass filter (vector
         search) followed by an expensive precise re-sort on the survivors.
    """
    postproc = MetadataReplacementPostProcessor(target_metadata_key="window")
    rerank = SentenceTransformerRerank(
        top_n=rerank_top_n, model="BAAI/bge-reranker-base"
    )
    return sentence_index.as_query_engine(
        similarity_top_k=similarity_top_k,
        node_postprocessors=[postproc, rerank],
    )


# ==============================================================================
# 4. ADVANCED TECHNIQUE #2 — AUTO-MERGING (HIERARCHICAL) RETRIEVAL
# ==============================================================================
# Idea: build a TREE of chunks at multiple sizes (e.g. 2048 / 512 / 128 tokens).
# Only the smallest "leaf" chunks are embedded and searched (precise). But if
# several leaves that share the same parent all get retrieved, we MERGE them up
# into the single bigger parent chunk — giving the LLM one coherent block of
# context instead of scattered fragments.
#
# DE analogy: rolling up fine-grained partitions into their parent partition
# when enough children are "hit", to reduce fragmentation.
# ------------------------------------------------------------------------------
def build_automerging_index(
    documents,
    llm,
    embed_model=EMBED_MODEL,
    save_dir="merging_index",
    chunk_sizes=None,
):
    """Build (or load) a hierarchical index of nested parent/child chunks."""
    chunk_sizes = chunk_sizes or [2048, 512, 128]

    # Produces nodes at every level of the hierarchy, with parent/child links.
    node_parser = HierarchicalNodeParser.from_defaults(chunk_sizes=chunk_sizes)
    nodes = node_parser.get_nodes_from_documents(documents)
    leaf_nodes = get_leaf_nodes(nodes)  # only the smallest chunks get embedded

    merging_context = ServiceContext.from_defaults(llm=llm, embed_model=embed_model)

    # The docstore must hold ALL nodes (parents included) so the retriever can
    # walk back UP the tree to merge children into their parent.
    storage_context = StorageContext.from_defaults()
    storage_context.docstore.add_documents(nodes)

    if not os.path.exists(save_dir):
        automerging_index = VectorStoreIndex(
            leaf_nodes,
            storage_context=storage_context,
            service_context=merging_context,
        )
        automerging_index.storage_context.persist(persist_dir=save_dir)
    else:
        automerging_index = load_index_from_storage(
            StorageContext.from_defaults(persist_dir=save_dir),
            service_context=merging_context,
        )
    return automerging_index


def get_automerging_query_engine(
    automerging_index, similarity_top_k=12, rerank_top_n=6
):
    """Query engine that retrieves leaf chunks, merges them, then re-ranks.

      - base_retriever: ordinary vector search over the leaf chunks.
      - AutoMergingRetriever: wraps it; when enough sibling leaves are hit, it
        replaces them with their parent node (the "merge").
      - SentenceTransformerRerank: final precise re-sort, keep best rerank_top_n.
    """
    base_retriever = automerging_index.as_retriever(similarity_top_k=similarity_top_k)
    retriever = AutoMergingRetriever(
        base_retriever, automerging_index.storage_context, verbose=True
    )
    rerank = SentenceTransformerRerank(
        top_n=rerank_top_n, model="BAAI/bge-reranker-base"
    )
    # IMPORTANT: pass the index's ServiceContext so this custom engine uses OUR
    # Groq LLM. Without it, RetrieverQueryEngine falls back to LlamaIndex's
    # global default LLM (OpenAI gpt-3.5-turbo), which Groq doesn't serve -> 404.
    return RetrieverQueryEngine.from_args(
        retriever,
        node_postprocessors=[rerank],
        service_context=automerging_index.service_context,
    )


# ==============================================================================
# 5. EVALUATION WITH TRULENS  (the "did it actually get better?" step)
# ==============================================================================
# TruLens scores each query/answer on the "RAG Triad":
#   - Answer Relevance   : does the answer address the question?
#   - Context Relevance  : were the retrieved chunks actually relevant?
#   - Groundedness       : is the answer supported BY the retrieved chunks
#                          (i.e. not hallucinated)?
# Each is itself judged by an LLM ("LLM-as-a-judge").
# ------------------------------------------------------------------------------
def load_eval_questions():
    """Read evaluation questions (one per line) and add a custom one."""
    questions = []
    if os.path.exists(EVAL_QUESTIONS_PATH):
        with open(EVAL_QUESTIONS_PATH, "r", encoding="utf-8") as f:
            for line in f:
                item = line.strip()
                if item:
                    questions.append(item)
    else:
        print(f"(No {EVAL_QUESTIONS_PATH} found — using a small built-in set.)")
        questions = [
            "What are the keys to building a career in AI?",
            "How can teamwork contribute to success in AI?",
        ]
    # You can append your own questions too:
    questions.append("What is the right AI job for me?")
    return questions


def get_prebuilt_trulens_recorder(query_engine, app_id):
    """Build a TruLens recorder wired with the three RAG-Triad feedbacks.

    This mirrors the course's utils.py helper. Imported lazily so the rest of
    the script can be read/run even if trulens-eval isn't installed.
    """
    import numpy as np
    from trulens_eval import Feedback, TruLlama
    from trulens_eval import OpenAI as TruLensOpenAI
    from trulens_eval.feedback import Groundedness

    # The judge is ALSO an LLM. Because configure_groq() set the OpenAI SDK's
    # env vars to Groq, this provider talks to Groq automatically — we just tell
    # it which Groq model to grade with.
    provider = TruLensOpenAI(model_engine=LLM_MODEL)  # the LLM that acts as the judge

    # 1) Answer Relevance — compare the user's input to the final output.
    answer_relevance = Feedback(
        provider.relevance_with_cot_reasons, name="Answer Relevance"
    ).on_input_output()

    # 2) Context Relevance — compare the input to each retrieved source chunk,
    #    then average the scores.
    context_relevance = (
        Feedback(provider.relevance_with_cot_reasons, name="Context Relevance")
        .on_input()
        .on(TruLlama.select_source_nodes().node.text)
        .aggregate(np.mean)
    )

    # 3) Groundedness — is the output supported by the retrieved context?
    grounded = Groundedness(groundedness_provider=provider)
    groundedness = (
        Feedback(grounded.groundedness_measure_with_cot_reasons, name="Groundedness")
        .on(TruLlama.select_source_nodes().node.text)
        .on_output()
        .aggregate(grounded.grounded_statements_aggregator)
    )

    return TruLlama(
        query_engine,
        app_id=app_id,
        feedbacks=[answer_relevance, context_relevance, groundedness],
    )


def evaluate_engine(tru, query_engine, app_id, eval_questions):
    """Run every eval question through an engine.

    If TruLens is available it records the RAG-Triad scores; if TruLens can't
    load (e.g. a version mismatch), we DON'T crash — we just run the questions
    and print the answers, so the pipeline still demonstrates the technique.
    """
    recorder = None
    if tru is not None:
        try:
            recorder = get_prebuilt_trulens_recorder(query_engine, app_id=app_id)
        except Exception as e:
            print(f"\n[TruLens scoring unavailable for '{app_id}' -> {e}]")
            print("[Skipping scoring; still showing the answers below.]")

    # The `with recorder` context captures inputs, outputs, retrieved context,
    # and the feedback scores for each query — when scoring is available.
    for question in eval_questions:
        if recorder is not None:
            with recorder:
                response = query_engine.query(question)
        else:
            response = query_engine.query(question)
        print(f"\nQ: {question}\nA: {response}")
    return recorder


# ==============================================================================
# 6. MAIN — run the three pipelines and compare them
# ==============================================================================
def main():
    configure_groq()

    # Shared LLM used by every pipeline below, now pointed at Groq.
    # - api_base/api_key: explicitly send requests to Groq (belt-and-suspenders
    #   on top of the env vars set in configure_groq()).
    # - is_chat_model=True: gpt-oss-120b is a chat model (uses the /chat endpoint).
    # - context_window=8192: matches the max_completion_tokens shown in the Groq
    #   playground; tells LlamaIndex how much it can safely pack into a prompt.
    llm = OpenAILike(
        model=LLM_MODEL,
        api_base=GROQ_API_BASE,
        api_key=os.environ["OPENAI_API_KEY"],
        is_chat_model=True,
        context_window=8192,
        temperature=LLM_TEMPERATURE,
    )

    # --- Ingest -------------------------------------------------------------
    document = load_documents()
    eval_questions = load_eval_questions()

    # Set up TruLens once. reset_database() clears prior runs so the
    # leaderboard only shows this session. (Imported lazily.) If TruLens isn't
    # compatible with this environment, evaluation is skipped entirely and the
    # three pipelines still run and print their answers.
    try:
        from trulens_eval import Tru

        tru = Tru()
        tru.reset_database()
    except Exception as e:
        print(f"\n[TruLens unavailable -> {e}]")
        print("[Evaluation/leaderboard will be skipped; pipelines still run.]\n")
        tru = None

    # --- Pipeline A: Basic RAG (baseline) -----------------------------------
    print("\n" + "=" * 70 + "\nPIPELINE A: Basic RAG\n" + "=" * 70)
    basic_engine = build_basic_query_engine(document, llm)
    print(basic_engine.query(
        "What are steps to take when finding projects to build your experience?"
    ))
    evaluate_engine(tru, basic_engine, "Direct Query Engine", eval_questions)

    # --- Pipeline B: Sentence-Window retrieval ------------------------------
    print("\n" + "=" * 70 + "\nPIPELINE B: Sentence-Window Retrieval\n" + "=" * 70)
    sentence_index = build_sentence_window_index(
        document, llm, save_dir="sentence_index"
    )
    sentence_engine = get_sentence_window_query_engine(sentence_index)
    print(sentence_engine.query(
        "how do I get started on a personal project in AI?"
    ))
    evaluate_engine(tru, sentence_engine, "Sentence Window Query Engine", eval_questions)

    # --- Pipeline C: Auto-Merging retrieval ---------------------------------
    print("\n" + "=" * 70 + "\nPIPELINE C: Auto-Merging Retrieval\n" + "=" * 70)
    # Note: pass the per-page `documents` list to the hierarchical parser. Here
    # we reuse the single combined Document, which also works fine.
    automerging_index = build_automerging_index(
        [document], llm, save_dir="merging_index"
    )
    automerging_engine = get_automerging_query_engine(automerging_index)
    print(automerging_engine.query(
        "How do I build a portfolio of AI projects?"
    ))
    evaluate_engine(tru, automerging_engine, "Automerging Query Engine", eval_questions)

    # --- Compare all three on the RAG Triad ---------------------------------
    if tru is not None:
        try:
            print("\n" + "=" * 70 + "\nLEADERBOARD (compare the three pipelines)\n" + "=" * 70)
            print(tru.get_leaderboard(app_ids=[]))
        except Exception as e:
            print(f"\n[Leaderboard unavailable -> {e}]")
    else:
        print("\n[TruLens evaluation was skipped — see notes above.]")

    # Launches an interactive dashboard at http://localhost:8501/
    # Commented out so the script can finish non-interactively. Uncomment to
    # explore the per-query scores and reasoning in your browser.
    # tru.run_dashboard()


if __name__ == "__main__":
    main()
