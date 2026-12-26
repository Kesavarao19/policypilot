from src.rag_pipeline import (
    normalize_citations,
    validate_citations
)


def test_citations():

    source_map = {
        "Source 1": {
            "evidence": "Employees receive 12 days of leave."
        },
        "Source 3": {
            "evidence": "Employees receive paid holidays."
        },
        "Graph Source 2": {
            "evidence": "Office working hours are 9:30 to 5:30."
        }
    }

    examples = [
        ("[Source 1]", 1, 0),
        ("【Source 1】【Source 3】", 2, 0),
        ("[Source\u202f1]", 1, 0),
        ("[Graph Source\u202f2]", 1, 0),
        ("[source 1]", 1, 0),
        ("[Source 99]", 0, 1),
        ("[Source 1][Source 1]", 1, 0),
        ("Answer without citations", 0, 0)
    ]

    for answer, expected_valid, expected_invalid in examples:

        normalized = normalize_citations(answer)

        valid, invalid = validate_citations(
            normalized,
            source_map
        )

        assert len(valid) == expected_valid
        assert len(invalid) == expected_invalid

        print("Original:", answer)
        print("Normalized:", normalized)
        print("Valid:", len(valid))
        print("Invalid:", len(invalid))
        print("PASSED")
        print("-" * 40)

    print("All citation tests passed successfully")


if __name__ == "__main__":
    test_citations()