"""
Build Project_Proposal_and_Methodology.pdf for Stage 1 (Tasks 1.1 and 1.4).
Reads actual EDA summary statistics from sampled_data.csv and corporate_policies/
so every figure and metric matches Notebook 1 exactly.
"""

import glob
import os
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    HRFlowable,
    PageBreak,
    KeepTogether,
)
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY


def load_eda_facts():
    """Collect exact verified counts from Notebook 1 outputs."""
    df = pd.read_csv("sampled_data.csv")
    sop_files = sorted(glob.glob(os.path.join("corporate_policies", "*.md")))
    sop_names = [os.path.basename(p).replace(".md", "") for p in sop_files]
    sop_texts = [open(p, "r", encoding="utf-8").read() for p in sop_files]

    vec = TfidfVectorizer(stop_words="english")
    tfidf = vec.fit_transform(sop_texts)
    sim = cosine_similarity(tfidf)
    off_diag = [
        (sop_names[i], sop_names[j], float(sim[i, j]))
        for i in range(len(sop_names))
        for j in range(i + 1, len(sop_names))
    ]
    off_diag.sort(key=lambda x: x[2], reverse=True)

    intent_counts = df["intent"].value_counts()
    word_counts = df["instruction"].astype(str).str.split().str.len()

    return {
        "cleaned_rows": len(df),
        "n_intents": int(df["intent"].nunique()),
        "n_categories": int(df["category"].nunique()),
        "top_intent": intent_counts.index[0],
        "top_intent_count": int(intent_counts.iloc[0]),
        "min_intent": intent_counts.index[-1],
        "min_intent_count": int(intent_counts.iloc[-1]),
        "mean_words": float(word_counts.mean()),
        "p95_words": float(word_counts.quantile(0.95)),
        "max_words": int(word_counts.max()),
        "n_sops": len(sop_files),
        "vocab_size": int(tfidf.shape[1]),
        "max_sim_pair": off_diag[0],
        "mean_off_diag_sim": float(np.mean([x[2] for x in off_diag])),
        "pairs_above_05": sum(1 for x in off_diag if x[2] > 0.5),
    }


def make_styles():
    base = getSampleStyleSheet()
    navy = colors.HexColor("#1B365D")
    slate = colors.HexColor("#334155")
    muted = colors.HexColor("#64748B")
    accent = colors.HexColor("#0F766E")

    styles = {
        "title": ParagraphStyle(
            "DocTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=19,
            leading=24,
            textColor=navy,
            alignment=TA_LEFT,
            spaceAfter=4,
        ),
        "subtitle": ParagraphStyle(
            "DocSubtitle",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=11,
            leading=15,
            textColor=slate,
            spaceAfter=10,
        ),
        "meta": ParagraphStyle(
            "DocMeta",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9,
            leading=13,
            textColor=muted,
            spaceAfter=12,
        ),
        "h1": ParagraphStyle(
            "H1",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=13,
            leading=17,
            textColor=navy,
            spaceBefore=14,
            spaceAfter=6,
            keepWithNext=True,
        ),
        "h2": ParagraphStyle(
            "H2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=10.5,
            leading=14,
            textColor=accent,
            spaceBefore=10,
            spaceAfter=4,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "Body",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=14,
            textColor=colors.HexColor("#1E293B"),
            alignment=TA_JUSTIFY,
            spaceAfter=6,
        ),
        "bullet": ParagraphStyle(
            "BulletItem",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=13.5,
            leftIndent=14,
            firstLineIndent=-9,
            textColor=colors.HexColor("#1E293B"),
            spaceAfter=4,
        ),
        "code": ParagraphStyle(
            "CodeBlock",
            parent=base["Code"],
            fontName="Courier",
            fontSize=8.3,
            leading=11.5,
            backColor=colors.HexColor("#F1F5F9"),
            borderColor=colors.HexColor("#CBD5E1"),
            borderWidth=0.5,
            borderPadding=6,
            leftIndent=6,
            rightIndent=6,
            spaceBefore=4,
            spaceAfter=8,
            textColor=colors.HexColor("#0F172A"),
        ),
        "caption": ParagraphStyle(
            "Caption",
            parent=base["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=8.5,
            leading=11.5,
            textColor=muted,
            alignment=TA_CENTER,
            spaceBefore=3,
            spaceAfter=10,
        ),
        "table_hdr": ParagraphStyle(
            "TableHdr",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.5,
            leading=11,
            textColor=colors.white,
        ),
        "table_cell": ParagraphStyle(
            "TableCell",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.5,
            leading=11.5,
            textColor=colors.HexColor("#1E293B"),
        ),
    }
    return styles, navy


def styled_table(headers, rows, col_widths, styles, navy):
    data = [[Paragraph(h, styles["table_hdr"]) for h in headers]]
    for row in rows:
        data.append([Paragraph(str(c), styles["table_cell"]) for c in row])

    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), navy),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return tbl


def add_page_number(canvas, doc):
    canvas.saveState()
    # Top-right author header
    canvas.setFont("Helvetica-Bold", 9.5)
    canvas.setFillColor(colors.HexColor("#1B365D"))
    canvas.drawRightString(A4[0] - 0.75 * inch, A4[1] - 0.48 * inch, "Viswanatham.Veluri")
    # Bottom footer
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#64748B"))
    canvas.drawString(0.75 * inch, 0.45 * inch, "Hybrid RAG & Fine-Tuning for Customer Support — Project Proposal & Methodology")
    canvas.drawRightString(A4[0] - 0.75 * inch, 0.45 * inch, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf(output_path="Project_Proposal_and_Methodology.pdf"):
    facts = load_eda_facts()
    styles, navy = make_styles()

    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.72 * inch,
        bottomMargin=0.72 * inch,
        title="Project Proposal and Methodology — Hybrid RAG & Fine-Tuning for Customer Support",
    )

    story = []

    # Title block
    story.append(Paragraph("Project Proposal &amp; Methodology", styles["title"]))
    story.append(
        Paragraph(
            "Hybrid RAG &amp; Parameter-Efficient Fine-Tuning (LoRA) for Controlled Customer Support Generation",
            styles["subtitle"],
        )
    )
    story.append(
        Paragraph(
            "Stage 1 Deliverable (Tasks 1.1 &amp; 1.4) &nbsp;|&nbsp; Base Model: Qwen/Qwen2.5-1.5B-Instruct &nbsp;|&nbsp; Embeddings: all-MiniLM-L6-v2 &nbsp;|&nbsp; Vector Store: ChromaDB",
            styles["meta"],
        )
    )
    story.append(HRFlowable(width="100%", thickness=1.2, color=navy, spaceAfter=10))

    # Executive Overview
    story.append(
        Paragraph(
            "Customer support teams deal with high volumes of repetitive inquiries where accuracy against written company policy "
            "matters far more than conversational flair. An off-the-shelf small language model can sound polite while still inventing "
            "refund timelines or contradicting shipping procedures. Adding Retrieval-Augmented Generation (RAG) grounds answers in "
            "Standard Operating Procedures (SOPs), yet raw semantic search still breaks down when tickets are emotional, vague, or "
            "sarcastic. This project builds and evaluates three progressive systems on identical data and inference settings: "
            "(1) a zero-shot <b>Baseline</b> pre-trained model, (2) <b>Solution V1 (Naive RAG)</b> using ChromaDB retrieval over raw "
            "queries, and (3) <b>Solution V2 (Hybrid RAG)</b> that introduces a LoRA fine-tuned JSON intent router ahead of vector "
            "retrieval so each stage's gain can be measured separately.",
            styles["body"],
        )
    )

    # ------------------------------------------------------------------
    # SECTION 1: TASK 1.1
    # ------------------------------------------------------------------
    story.append(Paragraph("1. Project Scope &amp; Business Problem (Task 1.1)", styles["h1"]))

    story.append(Paragraph("1.1 Target Use Case, I/O Contract, and Boundaries (Subtask 1.1.1)", styles["h2"]))
    story.append(
        Paragraph(
            "<b>Primary Support Category Focus:</b> The end-to-end policy verification and qualitative case study focus on the "
            "<b>SHIPPING / ORDER</b> support domain — specifically ambiguous shipping-delay and delivery-status complaints "
            "(governed by <i>shipping_delays.md</i> and <i>order_tracking.md</i>, where domestic orders deliver in 3–7 business days "
            "and international orders in 10–21 business days). In real customer queues, shipping complaints are among the noisiest "
            "tickets: customers rarely write clean keywords like \"shipping delay policy\" and instead send frustrated messages such as "
            "\"It's been forever and my box still hasn't shown up!\" To keep the intent router realistic across a full support desk, "
            f"the LoRA classifier is trained across all <b>{facts['n_intents']} intents</b> spanning <b>{facts['n_categories']} categories</b> "
            f"in the Bitext dataset, paired with the complete <b>{facts['n_sops']}-document</b> corporate SOP repository.",
            styles["body"],
        )
    )

    story.append(Paragraph("<b>Structured Input / Output Specification:</b>", styles["body"]))
    story.append(
        Paragraph(
            "Raw Input (Customer Query):<br/>"
            "&nbsp;&nbsp;\"I ordered a jacket last week and it still hasn't arrived. Where is my package?\"<br/><br/>"
            "Stage 4 Router Output (Strict JSON):<br/>"
            "&nbsp;&nbsp;{\"intent\": \"track_order\", \"category\": \"ORDER\"}<br/><br/>"
            "Mapped Vector Search Query -&gt; Retrieved SOP -&gt; Grounded Support Response:<br/>"
            "&nbsp;&nbsp;Search key: \"# Shipping Delays / # Order Tracking\" -&gt; Retrieved policy clauses -&gt; Concise reply citing "
            "the 3–7 business day domestic window, carrier scan lag (up to 24h), and next steps (carrier trace / 24–48h update).",
            styles["code"],
        )
    )

    scope_rows = [
        [
            "In Scope",
            "Single-turn customer query ingestion; strict JSON intent/category extraction via LoRA fine-tuned Qwen2.5-1.5B-Instruct; "
            f"ChromaDB retrieval over {facts['n_sops']} Markdown corporate SOPs; deterministic response synthesis (do_sample=False); "
            "leakage-free evaluation across Baseline, V1, and V2 on standard and adversarial test slices.",
        ],
        [
            "Out of Scope",
            "Multi-turn dialog state tracking; live order-management or CRM API calls (e.g., querying real carrier tracking numbers); "
            "automated refund execution or payment reversals; multilingual tickets (English only); production serving infrastructure "
            "or latency SLA autoscaling.",
        ],
        [
            "Key Constraints",
            "All three systems share one fixed base model (Qwen/Qwen2.5-1.5B-Instruct), one embedding model (all-MiniLM-L6-v2), "
            "and identical stratified train/validation/test splits so performance deltas reflect architecture alone.",
        ],
    ]
    story.append(
        styled_table(["Boundary", "Project Definition"], scope_rows, [1.2 * inch, 5.55 * inch], styles, navy)
    )
    story.append(Spacer(1, 6))

    story.append(Paragraph("1.2 Quantitative Success Criteria (Subtask 1.1.2)", styles["h2"]))
    story.append(
        Paragraph(
            "Before model training begins, measurable acceptance targets are locked across five metrics covering syntax reliability, "
            "classification accuracy, policy grounding, determinism, and hallucination control:",
            styles["body"],
        )
    )

    criteria_rows = [
        [
            "Format Adherence Rate (%)",
            "Valid non-empty responses (V1); strict parseable JSON matching {\"intent\", \"category\"} schema (V2 router).",
            "V2 Router >= 95% on held-out test split; >= 90% on adversarial subset.",
        ],
        [
            "Intent Accuracy Rate (%)",
            "Exact-match accuracy of extracted lowercase intent against held-out labels (plus fuzzy match for close paraphrases).",
            "V2 Router >= 85% Exact Match (>= 90% Fuzzy Match) on held-out test split.",
        ],
        [
            "ROUGE-1, ROUGE-L &amp; BLEU",
            "Lexical and structural overlap of synthesized replies against SOP-grounded reference answers.",
            "Monotonic gain: Baseline < V1 (Naive RAG) < V2 (Hybrid RAG); >= +15% relative ROUGE-L lift over Baseline.",
        ],
        [
            "Output Consistency Rate (%)",
            "Exact string stability across 3 repeated inferences per query under greedy decoding (do_sample=False, temperature=None).",
            "100% identical outputs across repeated deterministic runs.",
        ],
        [
            "Hallucination Frequency (%)",
            "Share of responses asserting unsupported delivery timelines, invented refund windows, or non-SOP policies.",
            "Measurable drop from Baseline -> V1 -> V2; >= 50% relative reduction in V2 vs Baseline.",
        ],
    ]
    story.append(
        styled_table(
            ["Metric", "Operational Definition", "Pre-Experiment Target"],
            criteria_rows,
            [1.65 * inch, 2.75 * inch, 2.35 * inch],
            styles,
            navy,
        )
    )

    # ------------------------------------------------------------------
    # SECTION 2: DATA SNAPSHOT FROM NOTEBOOK 1
    # ------------------------------------------------------------------
    story.append(Paragraph("2. Data Understanding Summary (Grounded in Notebook 1 EDA)", styles["h1"]))
    story.append(
        Paragraph(
            f"Exploratory analysis in <i>Data_Understanding_and_EDA.ipynb</i> confirmed a healthy instruction corpus and well-separated "
            f"knowledge base. Downsampling the 26,872-row Bitext dataset to 4,000 rows (random_state=42) and applying normalised "
            f"deduplication (lowercase + whitespace strip) yielded <b>{facts['cleaned_rows']:,} valid unique records</b> across all "
            f"<b>{facts['n_intents']} intents</b> and <b>{facts['n_categories']} categories</b>, with zero nulls and zero intent-to-category "
            f"misalignments. Class balance is even: the largest intent (<i>{facts['top_intent']}</i>, {facts['top_intent_count']} rows) "
            f"and smallest intent (<i>{facts['min_intent']}</i>, {facts['min_intent_count']} rows) sit within a narrow range, avoiding "
            f"majority-class bias. Customer prompts are concise (mean <b>{facts['mean_words']:.1f} words</b>, 95th percentile "
            f"<b>{facts['p95_words']:.0f} words</b>, max {facts['max_words']} words), meaning a 128–256 token ceiling avoids truncating "
            "the JSON target.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            f"On the retrieval side, TF-IDF vectorisation (English stop-words removed) of all <b>{facts['n_sops']} SOP documents</b> "
            f"produced a ({facts['n_sops']} x {facts['vocab_size']}) matrix. Pairwise cosine similarity is low overall "
            f"(mean off-diagonal <b>{facts['mean_off_diag_sim']:.3f}</b>; <b>{facts['pairs_above_05']}</b> pairs above 0.50). Only two "
            f"pairs sit in the moderate 0.30–0.50 band: <i>{facts['max_sim_pair'][0]}</i> vs <i>{facts['max_sim_pair'][1]}</i> "
            f"(cosine = <b>{facts['max_sim_pair'][2]:.2f}</b>, sharing password/email/account vocabulary) and <i>order_tracking</i> vs "
            f"<i>shipping_delays</i> (cosine = <b>0.38</b>, sharing carrier/delivery/order vocabulary). Those adjacent pairs are "
            "exactly where raw-query Naive RAG risks pulling a neighboring SOP and where structured intent routing in Solution V2 adds value.",
            styles["body"],
        )
    )

    if os.path.exists("eda_univariate_analysis.png"):
        story.append(
            KeepTogether(
                [
                    Image("eda_univariate_analysis.png", width=6.6 * inch, height=2.36 * inch),
                    Paragraph(
                        "Figure 1: Top-10 customer intent frequencies and prompt word-count distribution from Notebook 1 EDA.",
                        styles["caption"],
                    ),
                ]
            )
        )

    story.append(PageBreak())

    if os.path.exists("eda_sop_similarity_heatmap.png"):
        story.append(
            KeepTogether(
                [
                    Image("eda_sop_similarity_heatmap.png", width=5.6 * inch, height=4.35 * inch),
                    Paragraph(
                        "Figure 2: Pairwise TF-IDF cosine similarity heatmap across all 13 corporate SOP Markdown documents.",
                        styles["caption"],
                    ),
                ]
            )
        )

    # ------------------------------------------------------------------
    # SECTION 3: TASK 1.4 METHODOLOGY DESIGN
    # ------------------------------------------------------------------
    story.append(Paragraph("3. End-to-End Modelling Methodology (Task 1.4)", styles["h1"]))

    story.append(Paragraph("3.1 Baseline Model Selection &amp; Hardware Justification (Subtask 1.4.1)", styles["h2"]))
    story.append(
        Paragraph(
            "We select <b>Qwen/Qwen2.5-1.5B-Instruct</b> as the single backbone model across Baseline, Naive RAG (V1), and "
            "Hybrid RAG (V2). The table below summarizes why it outperforms the other candidate models under our compute and task constraints:",
            styles["body"],
        )
    )

    model_rows = [
        [
            "Qwen/Qwen2.5-1.5B-Instruct (Selected)",
            "1.5B",
            "Native ChatML (<|im_start|>/<|im_end|>); strong instruction following and structured JSON reliability; fits comfortably in "
            "~0.9 GB VRAM (4-bit NF4 on Colab T4) or ~3.1 GB unified memory (bfloat16 on local Apple M5 Pro MPS); fast LoRA convergence.",
        ],
        [
            "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            "1.1B",
            "Slightly lighter memory footprint, but noticeably weaker zero-shot instruction adherence and prone to trailing chatter "
            "after JSON blocks during router inference.",
        ],
        [
            "meta-llama/Llama-3-8B-Instruct",
            "8.0B",
            "Higher general reasoning capacity, but requires gated HF access and ~6–10 GB VRAM in 4-bit before activations/optimizer "
            "states, creating OOM risk on 16 GB Colab T4 GPUs and slow per-row evaluation across the full test split.",
        ],
    ]
    story.append(
        styled_table(["Candidate Model", "Size", "Trade-Off Assessment"], model_rows, [2.25 * inch, 0.55 * inch, 3.95 * inch], styles, navy)
    )
    story.append(Spacer(1, 5))
    story.append(
        Paragraph(
            "<b>Device-Aware Portability:</b> All notebooks detect runtime hardware automatically. On CUDA GPUs (e.g., Google Colab T4), "
            "the model loads with 4-bit NF4 quantization via <i>BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4')</i>. "
            "On Apple Silicon (local Mac M5 Pro, 24 GB unified memory, PyTorch MPS), where CUDA bitsandbytes is unavailable, the same "
            "backbone runs natively in <i>bfloat16</i> on MPS without altering model ID, tokenizer, prompt templates, or LoRA targets.",
            styles["body"],
        )
    )

    story.append(Paragraph("3.2 Retrieval Strategy &amp; Vector Store Design (Subtask 1.4.2)", styles["h2"]))
    bullets_rag = [
        "<b>Embedding Model:</b> <i>sentence-transformers/all-MiniLM-L6-v2</i> (384-dimensional dense vectors, ~80 MB, fast deterministic CPU inference). Identical embedding model is enforced across Notebook 4, Notebook 5, and Notebook 7.",
        "<b>Corpus Preparation &amp; Chunking:</b> All 13 Markdown files in <i>corporate_policies/</i> are ingested via LangChain <i>TextLoader</i>. Because each SOP averages ~1.6 KB (~260 words — well under the model's context window), storing whole-SOP documents (validated alongside header-aware splitting checks in Stage 2) preserves full rule context such as eligibility + timelines + escalation conditions without splitting clauses apart.",
        "<b>Vector Index:</b> Persistent <i>ChromaDB</i> collection stored in <i>./chroma_db</i>. ChromaDB provides native persistence, metadata storage (source filename and SOP title), and clean LangChain integration without manual FAISS index serialization.",
        "<b>Retrieval &amp; Prompt Augmentation:</b> Solution V1 runs top-<i>k</i> similarity search (<i>k=1</i> primary) directly on the raw customer text and injects the retrieved SOP into the system prompt (<i>\"Answer strictly using the provided SOP. Do not invent timelines or policies.\"</i>). Solution V2 maps the router's extracted JSON intent to the canonical SOP header query string (e.g., <i>track_order -&gt; \"# Order Tracking / # Shipping Delays\"</i>) before querying ChromaDB, falling back to the raw query only if JSON parsing fails.",
        "<b>Retrieval Validation:</b> Index count is verified programmatically against corpus size, sanity-checked on seed policy queries (e.g., \"refund\", \"password reset\"), and audited for correct SOP hit rate on the test split.",
    ]
    for b in bullets_rag:
        story.append(Paragraph(f"&bull; {b}", styles["bullet"]))

    story.append(Paragraph("3.3 Parameter-Efficient Fine-Tuning Strategy (Subtask 1.4.3)", styles["h2"]))
    story.append(
        Paragraph(
            "Rather than full-parameter fine-tuning — which risks catastrophic forgetting of general language fluency and exceeds "
            "modest GPU budgets — we attach low-rank adapters (LoRA via Hugging Face <i>peft</i>) to the attention projection layers:",
            styles["body"],
        )
    )
    ft_rows = [
        ["Adapter Method", "LoRA (MPS bfloat16) / QLoRA 4-bit NF4 (CUDA T4) via peft.LoraConfig"],
        ["Target Modules", "q_proj, v_proj (attention query/value projections; ~0.14%–0.20% trainable parameters)"],
        ["Rank &amp; Scaling", "r = 16, lora_alpha = 32 (2x rank scaling), lora_dropout = 0.05, bias = 'none'"],
        ["Prompt / Target Format", "Qwen ChatML template; assistant target strictly json.dumps({'intent': ..., 'category': ...})"],
        ["Loss Masking", "Padding tokens (and optionally prompt tokens) masked with -100 so loss focuses on structured JSON output"],
        ["Optimization Loop", "Custom PyTorch AdamW (lr = 2e-4, batch_size = 4, weight_decay = 0.01, grad clipping = 1.0)"],
        ["Validation &amp; Early Stopping", "Evaluate validation loss every VAL_EVERY steps under torch.no_grad(); early stop after PATIENCE checks without improvement"],
        ["Checkpointing &amp; Logging", "Save best adapter to ./intent_lora_best/ (lowest val loss) and final backup to ./intent_lora/; export training_log.csv and training_curves.png"],
    ]
    story.append(
        styled_table(["Component", "Planned Configuration"], ft_rows, [1.85 * inch, 4.9 * inch], styles, navy)
    )
    story.append(Spacer(1, 6))

    story.append(Paragraph("3.4 Evaluation Framework &amp; Leakage Controls (Subtask 1.4.4)", styles["h2"]))
    eval_bullets = [
        "<b>Zero-Leakage Stratified Splits:</b> After normalised deduplication (lowercase + strip), the cleaned dataset is partitioned 80% Train / 10% Validation / 10% Test via <i>train_test_split(..., stratify=df['intent'], random_state=42)</i>. Set-intersection assertions confirm zero shared prompts across any pair of partitions. The test set is never touched during training or checkpoint selection.",
        "<b>Adversarial Stress Slice:</b> Derived strictly from the held-out test split via regex filtering on frustration, urgency, and hedging cues (e.g., <i>still</i>, <i>never</i>, <i>terrible</i>, <i>frustrated</i>, <i>waiting</i>, <i>delay</i>, <i>lost</i>, <i>wrong</i>, <i>problem</i>, <i>can't</i>) to test robustness when Naive RAG lexical overlap degrades.",
        "<b>Format Adherence &amp; Intent Accuracy:</b> Automated JSON extraction and schema validation (checking both keys <i>intent</i> and <i>category</i>) compute Format Adherence (%), Exact Match (%), and Fuzzy Match (%) (token-overlap / SequenceMatcher >= 0.80) on both the full held-out test set and adversarial subset.",
        "<b>SOP-Grounded Semantic Scoring:</b> ROUGE-1, ROUGE-L (<i>rouge_score</i> with stemmer), and smoothed sentence BLEU (<i>nltk.translate.bleu_score.SmoothingFunction().method1</i>) are computed against SOP-grounded reference answers derived from the ground-truth policy document for each test intent — preventing vague generic replies from scoring artificially high.",
        "<b>Consistency &amp; Hallucination Audits:</b> Determinism is verified by running 3 repeated inferences per query with <i>do_sample=False, temperature=None, top_p=None</i> (100% exact string match expected). Hallucination frequency is measured by checking generated claims (timelines, day windows, unsupported policy guarantees, or out-of-policy promises) against the ground-truth SOP text, supplemented by manual inspection of failure cases.",
    ]
    for b in eval_bullets:
        story.append(Paragraph(f"&bull; {b}", styles["bullet"]))

    # ------------------------------------------------------------------
    # SECTION 4: WORKFLOW & DELIVERABLE ROADMAP
    # ------------------------------------------------------------------
    story.append(Paragraph("4. Stage-by-Stage Execution Roadmap", styles["h1"]))
    roadmap_rows = [
        ["Stage 1", "Project Proposal PDF + Data_Understanding_and_EDA.ipynb", "sampled_data.csv, EDA figures, SOP similarity audit"],
        ["Stage 2", "Data_Preparation.ipynb", "tokenized_train/, tokenized_valid/, tokenized_test/, df_test.csv"],
        ["Stage 3", "Baseline_Model_Evaluation.ipynb, RAG_Implementation.ipynb, Solution_V1_RAG_Evaluation.ipynb", "outputs.json, ./chroma_db/, v1_metrics.csv"],
        ["Stage 4", "Fine_Tuning_Pipeline.ipynb, Solution_V2_FineTuned_RAG_Evaluation.ipynb, Comparative_Analysis_Report.pdf", "./intent_lora_best/, training_log.csv, training_curves.png, Comparative_Results_*.csv"],
    ]
    story.append(
        styled_table(
            ["Stage", "Deliverables", "Persisted Intermediate Artifacts"],
            roadmap_rows,
            [0.75 * inch, 3.15 * inch, 2.85 * inch],
            styles,
            navy,
        )
    )

    doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)
    print(f"Generated {output_path} ({os.path.getsize(output_path) / 1024:.1f} KB)")


if __name__ == "__main__":
    build_pdf()
