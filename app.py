import gradio as gr
from WikiRAG_with_llm.wiki_llm import ask, MODELS, DEFAULT_ANSWER_MODEL, DEFAULT_JUDGE_MODEL, EXAMPLE_QUESTIONS


model_choices = list(MODELS.keys())

with gr.Blocks() as demo:
    gr.Markdown("## WikiRAG with LLM")
    with gr.Row():
        with gr.Column(scale=1):
            question = gr.Textbox(label="Question", lines=3)
            gr.Examples(examples=[[q] for q in EXAMPLE_QUESTIONS], inputs=[question],
                        label="Example questions")
            run = gr.Button("Ask", variant="primary")

            answer = gr.Textbox(label="LLM answer", lines=6)

            gr.Markdown("#### 1. Is the answer supported by the retrieved documents?")
            judge = gr.Markdown()

            gr.Markdown("#### 2. Does the answer match the reference answer from the dataset?")
            reference = gr.Textbox(label="Reference answer (dataset)", lines=2)
            gt_judge = gr.Markdown()

            with gr.Accordion("Models", open=True):
                answer_model = gr.Dropdown(model_choices, value=DEFAULT_ANSWER_MODEL,
                                           label="Answer LLM")
                judge_model = gr.Dropdown(model_choices, value=DEFAULT_JUDGE_MODEL,
                                          label="Judge LLM")

            with gr.Accordion("Settings", open=False):
                pool = gr.Radio(["all", "val", "train"], value="all", label="Search pool")
                mode = gr.Radio(["dense", "bm25", "hybrid"], value="hybrid", label="Mode")
                k = gr.Slider(1, 50, value=10, step=1, label="k")
                depth = gr.Slider(10, 200, value=50, step=10, label="Depth (hybrid)")
                rrf_k = gr.Slider(1, 100, value=60, step=1, label="RRF_k")
                w_dense = gr.Slider(0, 2, value=1.0, step=0.1, label="Dense weight")
                w_bm25 = gr.Slider(0, 2, value=1.0, step=0.1, label="BM25 weight")
                use_rerank = gr.Checkbox(value=True, label="Use reranker")
                n_cand = gr.Slider(10, 100, value=30, step=5, label="Rerank candidates")

        with gr.Column(scale=1):
            gr.Markdown("### Retrieved documents")
            docs = gr.Markdown()

    inputs = [question, k, pool, mode, n_cand, use_rerank, depth, rrf_k, w_dense, w_bm25,
              answer_model, judge_model]
    outputs = [answer, judge, reference, gt_judge, docs]
    run.click(ask, inputs, outputs)
    question.submit(ask, inputs, outputs)

if __name__ == "__main__":
    demo.launch(show_error=True)