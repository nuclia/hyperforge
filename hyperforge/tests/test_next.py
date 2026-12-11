import os

import pytest

from hyperforge.engine import main as arag_main
from hyperforge.interaction import AragAnswer
from hyperforge.minimal_fixtures import cassette_nua_key

NUA_KEY = os.environ.get(
    "NUA_KEY",
) or cassette_nua_key("https://europe-1.dp.progress.cloud/")


KB_DF8B4C24_2807_4888_AD6C_AE97357A638B = os.environ.get(
    "KB_DF8B4C24_2807_4888_AD6C_AE97357A638B"
) or cassette_nua_key("https://europe-1.dp.progress.cloud/")

CONFIG = {
    "execution_mode": "code",
    "description": "Default workflow for testing",
    "drivers": [
        {
            "name": "nuclia-docs",
            "provider": "nucliadb",
            "identifier": "nuclia-docs",
            "config": {
                "url": "https://europe-1.rag.progress.cloud/api",
                "manager": "https://europe-1.rag.progress.cloud/api",
                "kbid": "df8b4c24-2807-4888-ad6c-ae97357a638b",
                "key": KB_DF8B4C24_2807_4888_AD6C_AE97357A638B,
                "filters": [],
                "description": "Documentation of the Nuclia API, recipies, reference",
            },
        },
    ],
    "rules": {
        "rules": [
            {"prompt": "Be polite"},
            {
                "prompt": "The documentation of Nuclia is hosted at https://docs.nuclia.dev"
            },
        ]
    },
    "memory": {},
    "toolkits": [
        {"toolkit": "rephrase", "namespace": "rephrase"},
        {
            "toolkit": "nucliadb",
            "namespace": "basic_ask",
            "title": "",
            "sources": ["nuclia-docs"],
        },
        {"toolkit": "context_ops", "namespace": "context_ops"},
        {
            "toolkit": "static",
            "namespace": "static",
            "title": "",
            "context": "Cardamom bun is a pastry",
        },
        {"toolkit": "synthesis", "namespace": "summarize"},
    ],
    "workflow_code": (
        "queries = [question]\n"
        "contexts = []\n"
        "final_answer = ''\n"
        "final_citations = None\n"
        "is_answered = True\n"
        "related_questions = []\n"
        "metadata = {}\n"
        "wf_prep = rephrase__rephrase_query(question=question)\n"
        "queries = wf_prep['questions']\n"
        "for wf_q in queries:\n"
        "    wf_res = basic_ask__ask(question=wf_q)\n"
        "    wf_stage_ctxs = wf_res.get('contexts', [])\n"
        "    wf_val = context_ops__validate_contexts(question=wf_q, contexts=wf_stage_ctxs, prune=True)\n"
        "    contexts.extend(wf_val['contexts'])\n"
        "    wf_summaries = [c.get('summary', '') for c in wf_val['contexts'] if c.get('summary')]\n"
        "    wf_next_q = context_ops__rephrase_for_next(question=wf_q, summaries=wf_summaries)\n"
        "    wf_res = static__get_static_context()\n"
        "    wf_stage_ctxs = wf_res.get('contexts', [])\n"
        "    wf_val = context_ops__validate_contexts(question=wf_next_q['question'], contexts=wf_stage_ctxs, prune=True)\n"
        "    contexts.extend(wf_val['contexts'])\n"
        "wf_gen = summarize__synthesize_answer(question=question, contexts=contexts)\n"
        "final_answer = wf_gen['answer']\n"
        "final_citations = wf_gen['citations']\n"
        "is_answered = wf_gen['is_answered']\n"
        "output({'answer': final_answer, 'citations': final_citations, 'contexts': contexts, "
        "'related_questions': related_questions, 'is_answered': is_answered, 'metadata': metadata})\n"
    ),
}


@pytest.mark.asyncio
@pytest.mark.vcr(ignore_localhost=True)
async def test_nucliadb_next():
    answers = []

    async def callback(obj: AragAnswer):
        answers.append(obj)

    question_memory = await arag_main(
        agent_id="default",
        internal_nua=False,
        external_nua_api_key=NUA_KEY,
        question="How to use max_tokens in Nuclia? and what is a Cardamom bun",
        config=CONFIG,
        callback=callback,
        loaded_modules=["hyperforge_nucliadb"],
    )
    keywords = ["max_tokens", "Nuclia", "cardamom", "pastry"]
    assert question_memory.final_answer
    assert all(
        keyword.lower() in question_memory.final_answer.lower() for keyword in keywords
    )
