"""Unit & integration tests for the Learned Cortical Grammar Reader & Stage 3 EventFrames."""

from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path

from monty_lang.eval.reading_proof import (
    FlatVectorReadingBaseline,
    run_reading_comprehension_proof,
    verify_sdr_role_swap,
)
from monty_lang.learning.cortical_brain import CorticalBrain
from monty_lang.learning.cortical_reader import (
    ROLE_ID_AGENT,
    ROLE_ID_PATIENT,
    CorticalGrammarModel,
    CorticalReadingSession,
    OrthographicSDRIndex,
    encode_phrase_sdr,
    load_conllu,
    split_paragraphs_and_sentences,
    tokenize_sentence,
)
from monty_lang.llm_bridge.client import LLMBridge
from monty_lang.llm_bridge.config import LLMBridgeConfig
from monty_lang.pipelines.unified_chat import UnifiedMontyChat
from monty_lang.web.server import PlaygroundSession, start_playground_server

# Self-contained mini UD CoNLL-U corpus covering active, passive, negation, obliques,
# compounds, and pronouns so CI tests run in < 2s with zero external corpus dependency.
_MINI_CONLLU = """# sent_id = mini-1
# text = The grey wolf chased the injured elk across the ridge.
1	The	the	DET	DT	_	3	det	_	_
2	grey	grey	ADJ	JJ	_	3	amod	_	_
3	wolf	wolf	NOUN	NN	_	4	nsubj	_	_
4	chased	chase	VERB	VBD	_	0	root	_	_
5	the	the	DET	DT	_	7	det	_	_
6	injured	injured	ADJ	JJ	_	7	amod	_	_
7	elk	elk	NOUN	NN	_	4	obj	_	_
8	across	across	ADP	IN	_	10	case	_	_
9	the	the	DET	DT	_	10	det	_	_
10	ridge	ridge	NOUN	NN	_	4	obl	_	_
11	.	.	PUNCT	.	_	4	punct	_	_

# sent_id = mini-2
# text = The deer was chased by the wolf.
1	The	the	DET	DT	_	2	det	_	_
2	deer	deer	NOUN	NN	_	4	nsubj:pass	_	_
3	was	be	AUX	VBD	_	4	aux:pass	_	_
4	chased	chase	VERB	VBN	Voice=Pass	0	root	_	_
5	by	by	ADP	IN	_	7	case	_	_
6	the	the	DET	DT	_	7	det	_	_
7	wolf	wolf	NOUN	NN	_	4	obl:agent	_	_
8	.	.	PUNCT	.	_	4	punct	_	_

# sent_id = mini-3
# text = The timber sled was pulled by the lead husky.
1	The	the	DET	DT	_	3	det	_	_
2	timber	timber	NOUN	NN	_	3	compound	_	_
3	sled	sled	NOUN	NN	_	5	nsubj:pass	_	_
4	was	be	AUX	VBD	_	5	aux:pass	_	_
5	pulled	pull	VERB	VBN	Voice=Pass	0	root	_	_
6	by	by	ADP	IN	_	9	case	_	_
7	the	the	DET	DT	_	9	det	_	_
8	lead	lead	NOUN	NN	_	9	compound	_	_
9	husky	husky	NOUN	NN	_	5	obl:agent	_	_
10	.	.	PUNCT	.	_	5	punct	_	_

# sent_id = mini-4
# text = The backup valve did not open during the surge.
1	The	the	DET	DT	_	3	det	_	_
2	backup	backup	NOUN	NN	_	3	compound	_	_
3	valve	valve	NOUN	NN	_	6	nsubj	_	_
4	did	do	AUX	VBD	_	6	aux	_	_
5	not	not	PART	RB	Polarity=Neg	6	advmod	_	_
6	open	open	VERB	VB	_	0	root	_	_
7	during	during	ADP	IN	_	9	case	_	_
8	the	the	DET	DT	_	9	det	_	_
9	surge	surge	NOUN	NN	_	6	obl	_	_
10	.	.	PUNCT	.	_	6	punct	_	_

# sent_id = mini-5
# text = The cooling pump never failed during the shift.
1	The	the	DET	DT	_	3	det	_	_
2	cooling	cooling	NOUN	NN	_	3	compound	_	_
3	pump	pump	NOUN	NN	_	5	nsubj	_	_
4	never	never	ADV	RB	PronType=Neg	5	advmod	_	_
5	failed	fail	VERB	VBD	_	0	root	_	_
6	during	during	ADP	IN	_	8	case	_	_
7	the	the	DET	DT	_	8	det	_	_
8	shift	shift	NOUN	NN	_	5	obl	_	_
9	.	.	PUNCT	.	_	5	punct	_	_

# sent_id = mini-6
# text = Marie Curie discovered radium in 1898.
1	Marie	Marie	PROPN	NNP	_	2	flat	_	_
2	Curie	Curie	PROPN	NNP	_	3	nsubj	_	_
3	discovered	discover	VERB	VBD	_	0	root	_	_
4	radium	radium	NOUN	NN	_	3	obj	_	_
5	in	in	ADP	IN	_	6	case	_	_
6	1898	1898	NUM	CD	_	3	obl	_	_
7	.	.	PUNCT	.	_	3	punct	_	_

# sent_id = mini-7
# text = Later, polonium was isolated by her in the laboratory.
1	Later	later	ADV	RB	_	5	advmod	_	_
2	,	,	PUNCT	,	_	5	punct	_	_
3	polonium	polonium	NOUN	NN	_	5	nsubj:pass	_	_
4	was	be	AUX	VBD	_	5	aux:pass	_	_
5	isolated	isolate	VERB	VBN	Voice=Pass	0	root	_	_
6	by	by	ADP	IN	_	7	case	_	_
7	her	she	PRON	PRP	_	5	obl:agent	_	_
8	in	in	ADP	IN	_	10	case	_	_
9	the	the	DET	DT	_	10	det	_	_
10	laboratory	laboratory	NOUN	NN	_	5	obl	_	_
11	.	.	PUNCT	.	_	5	punct	_	_

# sent_id = mini-8
# text = She did not patent the radium process.
1	She	she	PRON	PRP	_	4	nsubj	_	_
2	did	do	AUX	VBD	_	4	aux	_	_
3	not	not	PART	RB	Polarity=Neg	4	advmod	_	_
4	patent	patent	VERB	VB	_	0	root	_	_
5	the	the	DET	DT	_	7	det	_	_
6	radium	radium	NOUN	NN	_	7	compound	_	_
7	process	process	NOUN	NN	_	4	obj	_	_
8	.	.	PUNCT	.	_	4	punct	_	_

# sent_id = mini-9
# text = Dr. Elena Rostova inspected the pressure manifold in Sector 4.
1	Dr.	Dr.	PROPN	NNP	_	3	compound	_	_
2	Elena	Elena	PROPN	NNP	_	3	flat	_	_
3	Rostova	Rostova	PROPN	NNP	_	4	nsubj	_	_
4	inspected	inspect	VERB	VBD	_	0	root	_	_
5	the	the	DET	DT	_	7	det	_	_
6	pressure	pressure	NOUN	NN	_	7	compound	_	_
7	manifold	manifold	NOUN	NN	_	4	obj	_	_
8	in	in	ADP	IN	_	9	case	_	_
9	Sector	Sector	PROPN	NNP	_	4	obl	_	_
10	4	4	NUM	CD	_	9	nummod	_	_
11	.	.	PUNCT	.	_	4	punct	_	_

# sent_id = mini-10
# text = It leaked cold brine across the floor.
1	It	it	PRON	PRP	_	2	nsubj	_	_
2	leaked	leak	VERB	VBD	_	0	root	_	_
3	cold	cold	ADJ	JJ	_	4	amod	_	_
4	brine	brine	NOUN	NN	_	2	obj	_	_
5	across	across	ADP	IN	_	7	case	_	_
6	the	the	DET	DT	_	7	det	_	_
7	floor	floor	NOUN	NN	_	2	obl	_	_
8	.	.	PUNCT	.	_	2	punct	_	_

# sent_id = mini-11
# text = She sealed the cracked gasket before noon.
1	She	she	PRON	PRP	_	2	nsubj	_	_
2	sealed	seal	VERB	VBD	_	0	root	_	_
3	the	the	DET	DT	_	5	det	_	_
4	cracked	cracked	ADJ	JJ	_	5	amod	_	_
5	gasket	gasket	NOUN	NN	_	2	obj	_	_
6	before	before	ADP	IN	_	7	case	_	_
7	noon	noon	NOUN	NN	_	2	obl	_	_
8	.	.	PUNCT	.	_	2	punct	_	_

# sent_id = mini-12
# text = Who discovered radium?
1	Who	who	PRON	WP	_	2	nsubj	_	_
2	discovered	discover	VERB	VBD	_	0	root	_	_
3	radium	radium	NOUN	NN	_	2	obj	_	_
4	?	?	PUNCT	.	_	2	punct	_	_

# sent_id = mini-13
# text = What did the wolf chase?
1	What	what	PRON	WP	_	5	obj	_	_
2	did	do	AUX	VBD	_	5	aux	_	_
3	the	the	DET	DT	_	4	det	_	_
4	wolf	wolf	NOUN	NN	_	5	nsubj	_	_
5	chase	chase	VERB	VB	_	0	root	_	_
6	?	?	PUNCT	.	_	5	punct	_	_

# sent_id = mini-14
# text = Did the backup valve open during the surge?
1	Did	do	AUX	VBD	_	5	aux	_	_
2	the	the	DET	DT	_	4	det	_	_
3	backup	backup	NOUN	NN	_	4	compound	_	_
4	valve	valve	NOUN	NN	_	5	nsubj	_	_
5	open	open	VERB	VB	_	0	root	_	_
6	during	during	ADP	IN	_	8	case	_	_
7	the	the	DET	DT	_	8	det	_	_
8	surge	surge	NOUN	NN	_	5	obl	_	_
9	?	?	PUNCT	.	_	5	punct	_	_

# sent_id = mini-15
# text = When did Marie Curie discover radium?
1	When	when	ADV	WRB	_	5	advmod	_	_
2	did	do	AUX	VBD	_	5	aux	_	_
3	Marie	Marie	PROPN	NNP	_	4	flat	_	_
4	Curie	Curie	PROPN	NNP	_	5	nsubj	_	_
5	discover	discover	VERB	VB	_	0	root	_	_
6	radium	radium	NOUN	NN	_	5	obj	_	_
7	?	?	PUNCT	.	_	5	punct	_	_

# sent_id = mini-16
# text = The dog bit the man.
1	The	the	DET	DT	_	2	det	_	_
2	dog	dog	NOUN	NN	_	3	nsubj	_	_
3	bit	bite	VERB	VBD	_	0	root	_	_
4	the	the	DET	DT	_	5	det	_	_
5	man	man	NOUN	NN	_	3	obj	_	_
6	.	.	PUNCT	.	_	3	punct	_	_

# sent_id = mini-17
# text = who is JK Rowling
1	who	who	PRON	WP	_	4	nsubj	_	_
2	is	be	AUX	VBZ	_	4	cop	_	_
3	JK	JK	PROPN	NNP	_	4	flat	_	_
4	Rowling	Rowling	PROPN	NNP	_	0	root	_	_
"""


def _train_mini_model(tmp_path: Path) -> tuple[CorticalGrammarModel, Path]:
    conllu = tmp_path / "mini.conllu"
    conllu.write_text(_MINI_CONLLU, encoding="utf-8")
    sents = load_conllu(conllu)
    # Repeat small synthetic set a few times so mini-batch Adam converges cleanly
    model = CorticalGrammarModel(sdr_bits=4096, bits_per_feat=2)
    model.train_from_conllu(sents * 6, epochs=12, batch_size=64, seed=7)
    model_path = model.save(tmp_path / "mini_reader.npz")
    return model, model_path


def test_conllu_parser_and_tokenizer(tmp_path: Path) -> None:
    sample = tmp_path / "mwt.conllu"
    sample.write_text(
        "# sent_id = s1\n"
        "# text = It's fine.\n"
        "1-2\tIt's\t_\t_\t_\t_\t_\t_\t_\t_\n"
        "1\tIt\tit\tPRON\tPRP\t_\t3\tnsubj\t_\t_\n"
        "2\t's\tbe\tAUX\tVBZ\t_\t3\tcop\t_\t_\n"
        "2.1\t_\t_\t_\t_\t_\t_\t_\t_\t_\n"
        "3\tfine\tfine\tADJ\tJJ\t_\t0\troot\t_\t_\n"
        "4\t.\t.\tPUNCT\t.\t_\t3\tpunct\t_\t_\n\n",
        encoding="utf-8",
    )
    sents = load_conllu(sample)
    assert len(sents) == 1
    assert [t.form for t in sents[0].tokens] == ["It", "'s", "fine", "."]

    assert tokenize_sentence("She didn't open Dr. Voss's valve.") == [
        "She",
        "did",
        "n't",
        "open",
        "Dr.",
        "Voss",
        "'s",
        "valve",
        ".",
    ]
    paras = split_paragraphs_and_sentences("First sentence. Second one.\n\nThird paragraph!")
    assert len(paras) == 3
    assert paras[0][0] == 0 and paras[1][0] == 0 and paras[2][0] == 1


def test_save_load_parity_and_sdr_role_swap(tmp_path: Path) -> None:
    model, model_path = _train_mini_model(tmp_path)
    reloaded = CorticalGrammarModel.load(model_path)

    forms = tokenize_sentence("The deer was chased by the wolf.")
    assert model.predict_upos(forms) == reloaded.predict_upos(forms)

    swap = verify_sdr_role_swap(reloaded)
    assert swap["passed"] is True
    assert swap["containment_agent_wolf_active"] >= 0.99
    assert swap["containment_agent_wolf_passive"] >= 0.99
    assert swap["containment_agent_wolf_swapped"] < 0.10
    assert swap["event_sdr_overlap_active_vs_passive"] > swap["event_sdr_overlap_active_vs_swapped"] + 0.25


def test_negation_and_cross_paragraph_pronoun_stm(tmp_path: Path) -> None:
    model, _ = _train_mini_model(tmp_path)
    sess = CorticalReadingSession(model)
    passage = (
        "Marie Curie discovered radium in 1898.\n\n"
        "Later, polonium was isolated by her in the laboratory. "
        "She did not patent the radium process."
    )
    events = sess.read_passage(passage)
    assert len(events) == 3
    assert all(ev.sdr_roundtrip_verified for ev in events)

    # Event 1: passive + pronoun resolution ("her" -> "Marie Curie")
    assert events[1].voice == "PRED_PASSIVE"
    assert events[1].agent == "Marie Curie"
    assert events[1].patient == "polonium"
    assert any(r.pronoun.lower() == "her" and r.resolved_to == "Marie Curie" for r in events[1].pronoun_resolutions)

    # Verify Stage 3 65k-bit SDR unbinding recovers Marie Curie in AGENT slot
    curie_sdr = encode_phrase_sdr("Marie Curie")
    ub_agent = sess.role_table.unbind(ROLE_ID_AGENT, events[1].event_sdr)
    ub_patient = sess.role_table.unbind(ROLE_ID_PATIENT, events[1].event_sdr)
    assert sess.role_table.containment(curie_sdr, ub_agent) >= 0.99
    assert sess.role_table.containment(curie_sdr, ub_patient) < 0.15

    # Event 2: negation polarity
    assert events[2].polarity == -1
    ans_neg = sess.answer_question("Did Marie Curie patent the radium process?")
    assert ans_neg.polarity == -1
    assert ans_neg.answer.lower().startswith("no")

    ans_who = sess.answer_question("Who isolated polonium?")
    assert "marie curie" in ans_who.answer.lower()

    ans_when = sess.answer_question("When did Marie Curie discover radium?")
    assert "1898" in ans_when.answer


def test_animate_and_inanimate_pronoun_disambiguation(tmp_path: Path) -> None:
    model, _ = _train_mini_model(tmp_path)
    sess = CorticalReadingSession(model)
    sess.read_passage(
        "Dr. Elena Rostova inspected the pressure manifold in Sector 4. "
        "It leaked cold brine across the floor. "
        "She sealed the cracked gasket before noon."
    )
    a_it = sess.answer_question("What leaked cold brine?")
    a_she = sess.answer_question("Who sealed the cracked gasket?")
    assert "manifold" in a_it.answer.lower()
    assert "rostova" in a_she.answer.lower()


def test_flat_vector_trapped_by_negation_while_monty_passes(tmp_path: Path) -> None:
    model, _ = _train_mini_model(tmp_path)
    passage = "The backup valve did not open during the surge."
    flat = FlatVectorReadingBaseline()
    flat.read_passage(passage)
    assert flat.answer_question("Did the backup valve open during the surge?").startswith("Yes")

    monty = CorticalReadingSession(model)
    monty.read_passage(passage)
    ans = monty.answer_question("Did the backup valve open during the surge?")
    assert ans.polarity == -1
    assert ans.answer.lower().startswith("no")

    # Sanity-check full proof runner API on mini model
    rep = run_reading_comprehension_proof(model, model_path="mini")
    assert rep.total_cases > 0
    assert rep.sdr_role_swap_proof["passed"] is True


def test_playground_reader_http_endpoints(tmp_path: Path) -> None:
    _, model_path = _train_mini_model(tmp_path)
    session = PlaygroundSession(
        LLMBridgeConfig(backend="mock"),
        runs_root=tmp_path,
        auto_load_understanding=False,
        reader_model_path=model_path,
    )
    server = start_playground_server(session, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        def _post(path: str, body: dict[str, object]) -> dict[str, object]:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}{path}",
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                return json.loads(resp.read().decode("utf-8"))

        read_res = _post(
            "/api/reader/read",
            {
                "text": (
                    "Marie Curie discovered radium in 1898. "
                    "Later, polonium was isolated by her in the laboratory. "
                    "She did not patent the radium process."
                ),
                "reset": True,
            },
        )
        assert read_res["llm_calls"] == 0
        assert read_res["total_events_count"] == 3

        ask_res = _post("/api/reader/ask", {"question": "Who isolated polonium?"})
        assert ask_res["llm_calls"] == 0
        assert "marie curie" in str(ask_res["answer"]).lower()

        neg_res = _post("/api/reader/ask", {"question": "Did Marie Curie patent the radium process?"})
        assert neg_res["llm_calls"] == 0
        assert neg_res["polarity"] == -1
    finally:
        server.shutdown()
        server.server_close()
        session.close()


def test_orthographic_sdr_and_cortical_hierarchy_in_chat(tmp_path: Path) -> None:
    idx = OrthographicSDRIndex(["j_k_rowling", "albert_einstein", "sweden", "world_health_organization"])
    hit = idx.match("JK rowlings")
    assert hit is not None and hit[0] == "j_k_rowling"
    assert idx.match("Albert Einsteins")[0] == "albert_einstein"  # type: ignore[index]
    assert idx.match("completely_fake_blorb") is None

    # Verify Level-1 UPOS cortical gating stops "who" from matching acronym "WHO"
    # and firing false one_shot_teach on "who is JK rowlings" (zero word blocklists!).
    model, _ = _train_mini_model(tmp_path)
    bridge = LLMBridge(LLMBridgeConfig(backend="mock"))
    brain = CorticalBrain(bridge, subspace_dim=64, seed=42)
    try:
        brain.store.upsert(
            "world_health_organization",
            description="Global public health agency (WHO).",
            family="org",
            facts={"define": "Global public health agency (WHO)."},
        )
        brain.store.add_alias("who", "world_health_organization")
        brain.store.upsert(
            "j_k_rowling",
            description="British author of Harry Potter.",
            family="person",
            facts={"define": "British author of Harry Potter."},
        )
        # Give WHO a causal edge so raw brain.mentions() WOULD falsely hijack "who"
        from monty_lang.storage import EdgeRecord

        brain.store.put_edge(EdgeRecord("world_health_organization", "j_k_rowling", relation="monitors", polarity=1))

        chat = UnifiedMontyChat(brain, solve_fn=lambda **_: {}, sleep_fn=dict, grammar=model)
        turn = chat.handle_message("who is JK rowlings", raw_mode=True)
        assert turn.organ == "ltm_lookup"
        assert turn.active_concept == "j_k_rowling"
        assert "Harry Potter" in turn.reply
    finally:
        brain.close()


def test_prose_ingest_to_stage3_event_frame_chat_recall(tmp_path: Path) -> None:
    from monty_lang.pipelines.prose_ingest import (
        build_prose_event_frame_store,
        clean_wikipedia_prose,
    )

    lead, sents = clean_wikipedia_prose(
        "{{Infobox element|name=Radium}}\n'''Radium''' is a [[chemical element]]. "
        "It was discovered by [[Marie Curie]] in 1898.<ref>cite</ref>\n== References ==\n* foo"
    )
    assert "Radium is a chemical element" in lead
    assert len(sents) == 2

    model, _ = _train_mini_model(tmp_path)
    bridge = LLMBridge(LLMBridgeConfig(backend="mock"))
    brain = CorticalBrain(bridge, subspace_dim=64, seed=42)
    try:
        for cid, desc in (
            ("radium", "Radium is a chemical element."),
            ("marie_curie", "Marie Curie was a physicist and chemist."),
            ("jupiter", "Jupiter is the largest planet in the Solar System."),
            ("planet", "A planet is a celestial body orbiting a star."),
            ("solar_system", "The Solar System is the Sun and objects orbiting it."),
        ):
            brain.store.upsert(cid, description=desc, family="wikipedia")

        raw_events = [
            (
                "radium",
                "discover",
                "discovered",
                "Marie Curie",
                "radium",
                "in 1898",
                "",
                1,
                "Radium was discovered by Marie Curie in 1898.",
            ),
            (
                "jupiter",
                "planet",
                "planet",
                "Jupiter",
                "largest planet",
                "",
                "in the Solar System",
                1,
                "Jupiter is the fifth planet from the Sun and the largest planet in the Solar System.",
            ),
        ]
        ef = build_prose_event_frame_store(
            raw_events,
            concept_resolver=lambda s: {
                "marie curie": "marie_curie",
                "radium": "radium",
                "jupiter": "jupiter",
                "solar system": "solar_system",
                "planet": "planet",
            }.get(s.lower().strip()),
        )
        brain.store.set_event_frames(ef)
        assert brain.store.event_frames is not None
        assert brain.store.event_frames.num_instances == 2

        chat = UnifiedMontyChat(brain, solve_fn=lambda **_: {}, sleep_fn=dict, grammar=model)
        t1 = chat.handle_message("Who discovered radium?", raw_mode=True)
        assert t1.organ == "event_frame_lookup"
        assert "marie" in t1.reply.lower() and "1898" in t1.reply

        chat.reset_conversation()
        t2 = chat.handle_message("What is the largest planet in our solar system?", raw_mode=True)
        assert t2.organ == "event_frame_lookup"
        assert "jupiter" in t2.reply.lower()
    finally:
        brain.close()
