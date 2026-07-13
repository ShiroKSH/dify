import datetime
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

from pytest_mock import MockerFixture

import core.rag.index_processor.index_processor as index_processor_module
from core.rag.index_processor.constant.index_type import IndexTechniqueType
from core.rag.index_processor.index_processor import IndexProcessor
from models.dataset import Dataset, Document


class TestIndexProcessor:
    def test_format_preview_supports_qa_preview_shape(self) -> None:
        preview = IndexProcessor().format_preview(
            "qa_model",
            {"qa_chunks": [{"question": "Q1", "answer": "A1"}]},
        )

        assert preview.chunk_structure == "qa_model"
        assert preview.total_segments == 1
        assert len(preview.qa_preview) == 1
        assert preview.qa_preview[0].question == "Q1"
        assert preview.qa_preview[0].answer == "A1"

    def test_index_and_clean_scopes_replacement_queries_to_dataset_owner(self, mocker: MockerFixture) -> None:
        dataset = SimpleNamespace(
            id="dataset-1",
            tenant_id="tenant-1",
            name="Dataset",
            summary_index_setting=None,
            chunk_structure="text_model",
        )
        document = SimpleNamespace(
            id="doc-1",
            tenant_id="tenant-1",
            dataset_id="dataset-1",
            name="Document",
            created_at=datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC),
        )
        segment = SimpleNamespace(index_node_id="node-1")

        read_session = MagicMock()

        def resolve_owner(statement):
            entity = statement.column_descriptions[0]["entity"]
            if entity is Dataset:
                return dataset
            if entity is Document:
                return document
            raise AssertionError(f"Unexpected entity: {entity}")

        read_session.scalar.side_effect = resolve_owner
        read_session.scalars.return_value.all.return_value = [segment]
        delete_session = MagicMock()
        write_session = MagicMock()
        write_session.scalar.return_value = 3
        mocker.patch.object(
            index_processor_module.session_factory,
            "create_session",
            side_effect=[nullcontext(read_session), nullcontext(delete_session), nullcontext(write_session)],
        )
        index_backend = mocker.patch.object(
            index_processor_module,
            "IndexProcessorFactory",
        ).return_value.init_index_processor.return_value

        IndexProcessor().index_and_clean(
            dataset_id="dataset-1",
            document_id="doc-1",
            original_document_id="original-doc",
            chunks={},
            batch="batch-1",
        )

        document_statement = next(
            call.args[0]
            for call in read_session.scalar.call_args_list
            if call.args[0].column_descriptions[0]["entity"] is Document
        )
        segment_statement = read_session.scalars.call_args.args[0]
        delete_statement = delete_session.execute.call_args.args[0]
        word_count_statement = write_session.scalar.call_args.args[0]
        segment_update_statement = write_session.execute.call_args.args[0]
        document_owner = {"doc-1", "dataset-1", "tenant-1"}
        original_document_owner = {"original-doc", "dataset-1", "tenant-1"}

        assert document_owner <= set(document_statement.compile().params.values())
        assert original_document_owner <= set(segment_statement.compile().params.values())
        assert original_document_owner <= set(delete_statement.compile().params.values())
        assert document_owner <= set(word_count_statement.compile().params.values())
        assert document_owner <= set(segment_update_statement.compile().params.values())
        index_backend.clean.assert_called_once_with(
            dataset,
            ["node-1"],
            with_keywords=True,
            delete_child_chunks=True,
        )
        index_backend.index.assert_called_once_with(dataset, document, {})

    def test_get_preview_output_scopes_document_to_dataset_owner(self, mocker: MockerFixture) -> None:
        dataset = SimpleNamespace(
            id="dataset-1",
            tenant_id="tenant-1",
            indexing_technique=IndexTechniqueType.ECONOMY,
            summary_index_setting=None,
        )
        document = SimpleNamespace(doc_language="English")
        session = MagicMock()

        def resolve_owner(statement):
            entity = statement.column_descriptions[0]["entity"]
            if entity is Dataset:
                return dataset
            if entity is Document:
                return document
            raise AssertionError(f"Unexpected entity: {entity}")

        session.scalar.side_effect = resolve_owner
        mocker.patch.object(
            index_processor_module.session_factory,
            "create_session",
            return_value=nullcontext(session),
        )
        processor = IndexProcessor()
        expected_preview = MagicMock()
        mocker.patch.object(processor, "format_preview", return_value=expected_preview)

        result = processor.get_preview_output(
            chunks={},
            dataset_id="dataset-1",
            document_id="doc-1",
            chunk_structure="text_model",
            summary_index_setting=None,
        )

        document_statement = next(
            call.args[0]
            for call in session.scalar.call_args_list
            if call.args[0].column_descriptions[0]["entity"] is Document
        )
        assert {"doc-1", "dataset-1", "tenant-1"} <= set(document_statement.compile().params.values())
        assert result is expected_preview
