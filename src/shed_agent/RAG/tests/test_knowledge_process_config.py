"""WeKnora knowledge_process_config_test.go 的本地文档配置用例。"""

import json

import pytest

from shed_agent.RAG import (
    ChunkingConfig, DocumentProcessPayload, FileType, ImageActionsConfig, ImageAttrCondition, ImageOCRAction,
    ImageProcessingConfig, Knowledge, KnowledgeBase, KnowledgeProcessOverrides, ParserEngineRule, QuestionGenerationConfig,
    VLMConfig, apply_knowledge_process_overrides, build_parent_child_configs, build_splitter_config_from_chunking,
    resolve_file_import_process_config,
    resolve_process_config,
)


def test_defaults_and_task_snapshot(monkeypatch):
    monkeypatch.delenv("WEKNORA_LANGUAGE", raising=False)
    kb = KnowledgeBase(id="kb", additional_capabilities=frozenset({"custom"}))
    assert kb.supports_any({"custom"})
    eff = resolve_process_config(kb)
    assert eff.summary_enabled and not eff.enable_multimodel and not eff.image_vector_enabled
    assert eff.image_attrs_enabled and eff.image_pipeline_id == "smartocr"
    assert [(c.prop, c.is_) for c in eff.image_actions.ocr.on] == [("contain.text", "block"), ("contain.data_visual", "true")]
    cc = eff.chunking_config
    base = build_splitter_config_from_chunking(cc)
    assert (base.chunk_size, base.chunk_overlap, base.separators) == (512, 50, ["\n\n", "\n", "。"])
    assert build_splitter_config_from_chunking(ChunkingConfig()).chunk_overlap == 80
    assert build_splitter_config_from_chunking(ChunkingConfig(chunk_size=512)).chunk_overlap == 0
    parent, child = build_parent_child_configs(cc, base)
    assert (parent.chunk_size, child.chunk_size, child.chunk_overlap) == (4096, 384, 76)
    document = Knowledge(id="doc", knowledge_base_id="kb", file_path="a.PDF")
    task = DocumentProcessPayload.from_knowledge(document, eff)
    assert task.file_type == "pdf" and task.file_name == "a.PDF"
    assert (task.attempt, task.question_count, task.language) == (1, 3, "zh-CN")
    assert not task.enable_multimodel and not task.enable_question_generation


def test_process_overrides_round_trip_and_snapshot_merge():
    kb = KnowledgeBase(
        id="kb", summary_model_id=" summary ",
        chunking_config=ChunkingConfig(
            chunk_size=512, chunk_overlap=50, enable_parent_child=True, strategy="heading", token_limit=256,
            parser_engine_rules=(ParserEngineRule(file_types=("pdf",), engine="builtin"),),
        ),
        vlm_config=VLMConfig(enabled=True, model_id="vlm", description_language="zh", custom_instructions="caption"),
        question_generation_config=QuestionGenerationConfig(enabled=True, question_count=6, custom_instructions="quiz"),
    )
    doc = Knowledge(id="doc", knowledge_base_id="kb", metadata=b'{"other":3}')
    opts = KnowledgeProcessOverrides(
        chunking_config=ChunkingConfig(chunk_size=1024),
        parser_engine_rules=(ParserEngineRule(file_types=(" .PDF ",), engine="mineru"),),
        summary_enabled=False, enable_multimodel=False,
        vlm_config=VLMConfig(model_id="alt"),
        question_generation_config=QuestionGenerationConfig(model_id=" ", enabled=False),
        image_pipeline_id="ob_cap_ocr", image_pipeline_params={"smartocr.a": 1},
        image_actions=ImageActionsConfig(ocr=ImageOCRAction(on=(ImageAttrCondition(prop="foo", is_="yes"),))),
        parser_engine_overrides={"mineru_api_key": "do-not-log"},
    )
    doc.set_process_overrides(opts)
    assert "do-not-log" not in repr((opts, doc))
    doc.metadata = json.dumps(doc.metadata)
    assert '"image_pipeline": "ob_cap_ocr"' in doc.metadata and '"is": "yes"' in doc.metadata
    assert doc.process_overrides() == opts
    eff = resolve_file_import_process_config(kb, ".PDF", doc.process_overrides(), enable_multimodel=True)
    assert not eff.summary_enabled and not eff.enable_multimodel
    assert eff.vlm_config.model_id == "alt" and eff.vlm_config.description_language == "zh"
    assert eff.vlm_config.custom_instructions == "caption"
    assert eff.question_generation_config.model_id == "summary" and not eff.question_generation_config.enabled
    assert eff.question_generation_config.custom_instructions == "quiz"
    assert eff.image_attrs_enabled and eff.image_pipeline_id == "smartocr"
    assert eff.image_actions == opts.image_actions
    cc = eff.chunking_config
    assert cc.chunk_size == 1024 and cc.chunk_overlap == 50 and not cc.enable_parent_child
    assert cc.resolve_parser_engine("PDF") == "mineru" and cc.resolve_parser_engine("md") == ""
    parent, child = build_parent_child_configs(cc, build_splitter_config_from_chunking(cc))
    assert parent.strategy == child.strategy == "heading" and child.token_limit == 256
    assert kb.chunking_config.enable_parent_child and kb.chunking_config.chunk_size == 512
    assert resolve_process_config(kb).enable_multimodel
    doc.set_process_overrides(None)
    assert doc.metadata == {"other": 3} and doc.process_overrides() is None


def test_image_pipeline_overrides_are_a_unit():
    kb = KnowledgeBase(id="kb", image_processing_config=ImageProcessingConfig(
        image_pipeline_id="caption_ocr", image_pipeline_params={"default.ocr_enabled": False, "smartocr.preprocess.mode": "auto"},
        image_vector_enabled=True,
    ))
    first = resolve_process_config(kb, KnowledgeProcessOverrides(image_attrs_enabled=False))
    assert first.image_pipeline_id == "smartocr" and first.image_attrs_enabled
    assert first.image_pipeline_params == {"smartocr.preprocess.mode": "auto"}
    first.image_pipeline_params.clear()
    assert kb.image_processing_config.image_pipeline_params["smartocr.preprocess.mode"] == "auto"
    override = resolve_process_config(kb, KnowledgeProcessOverrides(
        image_pipeline_params={"smartocr.ocr_on_unobserved": False}, image_vector_enabled=False,
    ))
    assert override.image_pipeline_params == {"smartocr.ocr_on_unobserved": False}
    assert kb.image_vector_enabled and not override.image_vector_enabled
    explicit = resolve_process_config(kb, KnowledgeProcessOverrides(
        image_attrs_enabled=False, image_pipeline_id="default", image_actions=ImageActionsConfig(),
        image_pipeline_params={"default.caption_enabled": False},
    ))
    assert explicit.image_attrs_enabled and explicit.image_actions.ocr.on
    assert explicit.image_pipeline_params == {"smartocr.preprocess.mode": "auto"}


def test_validate_before_replacing_metadata():
    kb = KnowledgeBase(id="kb")
    doc = Knowledge(id="doc", knowledge_base_id="kb")
    previous = KnowledgeProcessOverrides(summary_enabled=False)
    assert not apply_knowledge_process_overrides(kb, doc, previous).summary_enabled
    with pytest.raises(ValueError, match="4000"):
        apply_knowledge_process_overrides(kb, doc, KnowledgeProcessOverrides(
            question_generation_config=QuestionGenerationConfig(custom_instructions="x" * 4001),
        ))
    assert doc.process_overrides() == previous


@pytest.mark.parametrize("pipeline_id", ["", "   ", "unregistered", "caption_ocr", "default"])
def test_manual_image_parameters_cannot_disable_smartocr(pipeline_id):
    kb = KnowledgeBase(id="kb")
    overrides = KnowledgeProcessOverrides(
        enable_multimodel=True, image_pipeline_id=pipeline_id, image_attrs_enabled=False,
        image_pipeline_params={"default.caption_enabled": False, "default.ocr_enabled": False},
    )
    for ext in ("pdf", "md"):
        eff = resolve_file_import_process_config(kb, ext, overrides)
        assert eff.image_pipeline_id == "smartocr" and eff.image_attrs_enabled
        assert eff.image_pipeline_params is None and eff.enable_multimodel


def test_legacy_and_unknown_kb_pipeline_ids_use_smartocr():
    for name, attrs in (("unknown", True), ("unknown", False), (" ob_cap_ocr ", False), ("caption_ocr", True)):
        image = ImageProcessingConfig(image_attrs_enabled=attrs, image_pipeline_id=name)
        eff = resolve_process_config(KnowledgeBase(id="kb", image_processing_config=image))
        assert eff.image_pipeline_id == "smartocr" and eff.image_attrs_enabled


def test_import_validation():
    kb = KnowledgeBase(id="kb")
    for ext in (FileType.HTML, "doc", ".MP4", "wav", ""):
        with pytest.raises(ValueError, match="unsupported file type"):
            resolve_file_import_process_config(kb, ext)
    with pytest.raises(ValueError, match="4000"):
        resolve_file_import_process_config(kb, "md", KnowledgeProcessOverrides(
            vlm_config=VLMConfig(custom_instructions="论" * 4001),
        ))
