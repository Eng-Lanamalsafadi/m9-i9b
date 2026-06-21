"""Slot extraction — fill the named slots a shape's Cypher template needs.

Each shape in `shapes.CANONICAL_CYPHER` carries `$param` placeholders.
Your `extract_slots(question, shape)` returns a dict whose keys are the
parameter names the template expects, e.g.:

  ShapeId.Q1 → {"ingredient": "ginger"}
  ShapeId.Q5 → {"cuisine": "Sichuan", "ingredient": "ginger"}
  ShapeId.Q9 → {"cuisine": "Italian"}
  ShapeId.Q10 → {"max_minutes": 30}
  ShapeId.Q14 → {"ingredient": "ginger", "exclude_ingredient": "garlic"}

See `data/eval_questions.jsonl` for the gold (question_text, shape, slots)
triples used by the autograder.
"""
import re
import spacy
from .shapes import ShapeId



CUISINE_VOCAB = {
    "italian": "Italian", "sichuan": "Sichuan", "chinese": "Chinese",
    "asian": "Asian", "world": "World", "mexican": "Mexican",
    "french": "French", "indian": "Indian", "japanese": "Japanese",
    "thai": "Thai", "mediterranean": "Mediterranean"
}

INGREDIENT_VOCAB = {
    "ginger": "ginger", "garlic": "garlic", "basil": "basil",
    "peppercorn": "peppercorn", "tomato": "tomato", "onion": "onion",
    "chicken": "chicken", "beef": "beef", "pork": "pork",
    "tofu": "tofu", "rice": "rice", "noodles": "noodles",
    "soy sauce": "soy sauce"
}

TECHNIQUE_VOCAB = {
    "wok": "wok", "braise": "braise", "stir-fry": "stir-fry",
    "steam": "steam", "roast": "roast", "bake": "bake"
}

# Load spaCy model for extracting Author names via PERSON entity tags
try:
    nlp = spacy.load("en_core_web_sm")
except Exception:
    # Fallback if model loading differs in target environments
    nlp = None

def _extract_author(question: str) -> str:
    """Helper method utilizing spaCy NER or regex fallback to isolate author names."""
    if nlp:
        doc = nlp(question)
        person_ents = [ent.text for ent in doc.ents if ent.label_ == "PERSON"]
        if person_ents:
            return person_ents[0].strip()
            
    # Clean fallback pattern parsing for "by author X" or "by X"
    match = re.search(r"by\s+(?:author\s+)?([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)", question)
    if match:
        return match.group(1).strip()
    return ""    

def extract_slots(question: str, shape: ShapeId) -> dict:
    """Extract slot values for the given shape from the question text.

    Suggested approach:
      - spaCy NER for PERSON entities (q2, q8 author slot).
      - A short hand-authored vocabulary list of the cuisines and
        ingredients in the recipe KG — string-match the question against
        it case-insensitively. The lists are small (16 cuisines, 40
        ingredients) so a literal-match approach is fine.
      - For q10: a regex like `under (\\d+)\\s*minutes` to pull the
        integer threshold.
      - For q14: split the question on "but not" / "without" to get the
        positive and negative ingredient slots.

    Return a dict whose keys EXACTLY match the `$param` names in
    shapes.CANONICAL_CYPHER[shape]. Returning a slot dict missing a
    required parameter will surface as a Neo4j ParameterMissing error
    at query time — that is fail-loud and desired.

    Values must be the canonical form the KG uses (e.g., 'Italian' not
    'italian'; 'ginger' not 'Ginger'). Match against the schema vocabulary
    rather than echoing the surface form of the question.
    """
    # TODO (slot extraction):
    # 1. For the given shape, list the parameter names you need to fill.
    # 2. For each parameter, use a vocabulary list or a regex over the
    #    question text to extract the value in canonical form.
    # 3. Return the dict.
    slots = {}
    q_lower = question.lower()

    # --- Matchers for Vocabulary Entities ---
    def get_cuisine():
        for k, v in CUISINE_VOCAB.items():
            if k in q_lower:
                return v
        return None

    def get_ingredient(text_segment):
        for k, v in INGREDIENT_VOCAB.items():
            if k in text_segment:
                return v
        return None

    def get_technique():
        for k, v in TECHNIQUE_VOCAB.items():
            if k in q_lower:
                return v
        return None

    # --- Shape-Specific Extraction Blocks ---
    if shape == ShapeId.Q1:
        # Find recipes that use ginger
        slots["ingredient"] = get_ingredient(q_lower)

    elif shape == ShapeId.Q2:
        # Find recipes by author Maria Rossi
        slots["author"] = _extract_author(question)

    elif shape in (ShapeId.Q3, ShapeId.Q4, ShapeId.Q9, ShapeId.Q11):
        # Q3/Q4 direct/hierarchical cuisine, Q9 popularity, Q11 inverse ingredients
        slots["cuisine"] = get_cuisine()

    elif shape in (ShapeId.Q5, ShapeId.Q6):
        # Conjunction patterns: Cuisine + Ingredient
        slots["cuisine"] = get_cuisine()
        slots["ingredient"] = get_ingredient(q_lower)

    elif shape == ShapeId.Q7:
        # Find recipes that require wok technique
        slots["technique"] = get_technique()

    elif shape == ShapeId.Q8:
        # Conjunction pattern: Author + Ingredient
        slots["author"] = _extract_author(question)
        slots["ingredient"] = get_ingredient(q_lower)

    elif shape == ShapeId.Q10:
        # Find recipes with prep time under 30 minutes
        match = re.search(r"under\s+(\d+)\s*minutes", q_lower)
        if match:
            slots["max_minutes"] = int(match.group(1))

    elif shape == ShapeId.Q12:
        # Find authors of Sichuan recipes
        slots["cuisine"] = get_cuisine()

    elif shape == ShapeId.Q13:
        # Find recipes that use peppercorn or any subtype
        slots["ingredient"] = get_ingredient(q_lower)

    elif shape == ShapeId.Q14:
        # Find recipes that use ginger but not garlic (Negation split)
        split_keyword = "but not" if "but not" in q_lower else "without"
        parts = q_lower.split(split_keyword)
        slots["ingredient"] = get_ingredient(parts[0])
        slots["exclude_ingredient"] = get_ingredient(parts[1]) if len(parts) > 1 else None

    elif shape == ShapeId.Q15:
        # Find recipes optionally tagged with <technique>
        slots["technique"] = get_technique()

    return slots