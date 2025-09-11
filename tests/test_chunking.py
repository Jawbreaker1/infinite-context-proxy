from indexer.utils import chunk_by_tokens


def test_chunk_by_tokens_no_overlap():
    text = "\n".join([f"line {i}" for i in range(50)]) + "\n"
    chunks = chunk_by_tokens(text, start_line=0, target_tokens=10, overlap_tokens=0)
    # Ensure consecutive chunks do not overlap in line indices
    for (s1, e1, _), (s2, e2, __) in zip(chunks, chunks[1:]):
        assert s2 >= e1


def test_chunk_by_tokens_with_overlap():
    text = "\n".join([f"x{i}" for i in range(50)]) + "\n"
    chunks = chunk_by_tokens(text, start_line=0, target_tokens=10, overlap_tokens=5)
    # Ensure at least some overlap occurs between adjacent chunks
    overlapped = False
    for (s1, e1, _), (s2, e2, __) in zip(chunks, chunks[1:]):
        if s2 < e1:
            overlapped = True
            break
    assert overlapped, "Expected some overlap between chunks when overlap_tokens > 0"

