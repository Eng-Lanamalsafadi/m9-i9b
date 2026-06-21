"""Intent classifier — map NL question to a canonical ShapeId.

This file is your responsibility. Read the 15 supported shapes in
`shapes.ShapeId` and `shapes.CANONICAL_CYPHER`, then implement
`detect_shape` so that each of the 15 canonical eval questions in
`data/eval_questions.jsonl` is classified to the gold shape, and
adversarial / off-template questions return None.

The deterministic mapper is the production-discipline arm of M9B; a
classifier that returns the wrong shape on a supported question is a
real bug, and a classifier that returns a confident answer on an
off-template question is the silent-failure mode the Reading warns
against. Prefer None over a false positive.
"""
import re
from .shapes import ShapeId


def detect_shape(question: str) -> ShapeId | None:
    """Classify the question into one of the 15 ShapeId values, or None.

    Suggested approach: a small set of keyword / regex rules over the
    question text that match the shape vocabulary used by the recipe
    KG. Look for cues such as:
      - "by author <name>", "by <Name>"   → author shapes
      - "<cuisine name>"                  → cuisine shapes
      - "use <ingredient>", "with <ingredient>" → ingredient shapes
      - "but not <ingredient>"            → q14 (negation)
      - "ranked by popularity" / "most popular" → q9
      - "under <N> minutes"               → q10
      - "ingredients used in"             → q11 (inverse)
      - "authors of"                      → q12
      - "or any subtype" / "or any kind"  → q13
      - "optionally tagged"               → q15
      - "require <technique>"             → q7

    For cuisines and ingredients, you can use the schema label vocabulary
    (Cuisine.name values, Ingredient.name values) to disambiguate which
    slot type the question is naming. A spaCy NER pass on PERSON entities
    helps for q2 / q8.

    Returns None when no rule fires — the orchestrator raises
    UnsupportedQueryError in that case, which is the correct behaviour
    for an out-of-scope question.
    """
    # TODO (intent classifier):
    # 1. Lowercase the question for pattern matching.
    # 2. Apply rules in priority order — more-specific shapes (q14
    #    "but not", q8 "by ... that use") before less-specific (q1, q3).
    # 3. Return the matching ShapeId, or None if nothing matches.
    KG_CUISINES = {
    "italian", "asian", "sichuan", "chinese", "world", "mexican", 
    "french", "indian", "japanese", "thai", "mediterranean"
}

KG_INGREDIENTS = {
    "ginger", "garlic", "basil", "peppercorn", "tomato", "onion", 
    "chicken", "beef", "pork", "tofu", "rice", "noodles", "soy sauce"
}

def detect_shape(question: str) -> ShapeId | None:
    """Classify the question into one of the 15 ShapeId values, or None.

    Returns None when no rule fires — the orchestrator raises
    UnsupportedQueryError in that case, which is the correct behaviour
    for an out-of-scope question.
    """
    # 1. Lowercase the question for robust pattern matching
    q = question.lower().strip()

    # Context cues / structural markers
    has_author_cue = "by author" in q or "by " in q
    has_ingredient_cue = "use " in q or "with " in q
    has_negation_cue = "but not" in q or "without" in q
    
    # Detect entity vocabulary presence safely
    contains_cuisine = any(c in q for c in KG_CUISINES)
    contains_ingredient = any(i in q for i in KG_INGREDIENTS)

    # 2. Apply rules in strict priority order (specific complex shapes -> simple shapes)

    # --- Negation Shapes ---
    if has_negation_cue and has_ingredient_cue:
        return ShapeId.Q14  # Find recipes that use X but not Y

    # --- Structural / Modifier-Heavy Patterns ---
    if "ranked by popularity" in q or "most popular" in q:
        return ShapeId.Q9   # Find Italian recipes ranked by popularity
        
    if "under" in q and "minutes" in q:
        return ShapeId.Q10  # Find recipes with prep time under N minutes

    if "ingredients used in" in q:
        return ShapeId.Q11  # Find ingredients used in Italian recipes

    if "authors of" in q:
        return ShapeId.Q12  # Find authors of Sichuan recipes

    if "or any subtype" in q or "or any kind" in q:
        return ShapeId.Q13  # Find recipes that use peppercorn or any subtype

    if "optionally tagged" in q or "optional match" in q:
        return ShapeId.Q15  # Find recipes optionally tagged with <technique>

    if "require" in q and "technique" in q:
        return ShapeId.Q7   # Find recipes that require wok technique

    # --- Multi-Hop Conjunction Shapes ---
    if has_author_cue and has_ingredient_cue:
        return ShapeId.Q8   # Find recipes by author Maria Rossi that use basil

    if contains_cuisine and has_ingredient_cue:
        # Differentiate between hierarchical traversal and direct cuisine matching
        # Hierarchy triggers on broad regions known to have subcategories (e.g., Asian, Chinese)
        if "asian" in q or "chinese" in q:
            return ShapeId.Q6   # Find Chinese recipes that use ginger (hierarchical)
        return ShapeId.Q5       # Find Sichuan recipes that use ginger (direct conjunction)

    # --- Single-Hop Base Shapes ---
    if has_author_cue:
        return ShapeId.Q2   # Find recipes by author Maria Rossi

    if contains_cuisine:
        if "asian" in q or "chinese" in q:
            return ShapeId.Q4   # Find Asian recipes (hierarchical traversal)
        return ShapeId.Q3       # Find Italian recipes (direct match)

    if has_ingredient_cue:
        return ShapeId.Q1   # Find recipes that use ginger

    # 3. Prefer None over a false positive for off-template / adversarial inputs
    return None