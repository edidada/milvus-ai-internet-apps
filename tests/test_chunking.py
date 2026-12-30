from milvus_ai_apps.chunking import TextChunker


def test_empty_text_returns_no_chunks() -> None:
    assert TextChunker().split("  \n\n \t ") == []


def test_short_chinese_text_is_one_chunk() -> None:
    chunks = TextChunker(chunk_size=50, chunk_overlap=10).split("向量数据库用于相似性检索。")
    assert len(chunks) == 1
    assert chunks[0].index == 0
    assert "向量数据库" in chunks[0].content


def test_long_document_splits_within_bound_and_overlaps() -> None:
    chunker = TextChunker(chunk_size=80, chunk_overlap=20)
    text = " ".join(
        f"Sentence {i} discusses vector search and retrieval quality." for i in range(40)
    )
    chunks = chunker.split(text)

    assert len(chunks) > 3
    assert [chunk.index for chunk in chunks] == list(range(len(chunks)))
    assert all(0 < len(chunk.content) <= 80 for chunk in chunks)
    assert any(
        chunks[i].content[-15:] in chunks[i + 1].content for i in range(len(chunks) - 1)
    )


def test_cjk_sentences_join_without_spaces() -> None:
    chunks = TextChunker(chunk_size=100, chunk_overlap=0).split("第一句。第二句。")
    assert len(chunks) == 1
    assert chunks[0].content == "第一句。第二句。"


def test_single_long_atom_is_hard_split_with_overlap() -> None:
    chunks = TextChunker(chunk_size=100, chunk_overlap=20).split("a" * 250)
    assert [len(chunk.content) for chunk in chunks] == [100, 100, 90]
    assert chunks[1].content.startswith(chunks[0].content[-20:])
    assert chunks[2].content.startswith(chunks[1].content[-20:])


def test_markdown_headings_produce_section_paths() -> None:
    text = (
        "# 总则\n公司制度总则。\n"
        "## 报销\n员工需要在财务系统提交发票。\n"
        "## 审批\n审批通常五个工作日完成。"
    )
    chunks = TextChunker(chunk_size=100, chunk_overlap=0).split(text)
    assert [chunk.section for chunk in chunks] == ["总则", "总则 > 报销", "总则 > 审批"]
    assert "员工需要" in chunks[1].content
    assert [chunk.index for chunk in chunks] == [0, 1, 2]


def test_invalid_chunker_configuration_raises() -> None:
    for chunk_size, chunk_overlap in [(0, 0), (100, 100), (100, -1), (100, 120)]:
        try:
            TextChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        except ValueError:
            continue
        raise AssertionError((chunk_size, chunk_overlap))