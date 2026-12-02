# Shared prompt: from a test condition to a check (DRAFT)

Copy everything below the line into your AI assistant. Fill in the two
brackets. Then read what comes back and confirm it tests what *you* meant.
Tag the result with a Provenance tag (student-written / AI-assisted /
AI-generated, student-reviewed).

---

I'm testing one Stage of a face-recognition pipeline in Python. Turn my test
condition, written in plain English, into ONE deterministic check.

**The Stage contract (do not change it):**
- `my_enroll(personas, background) -> model`. `personas` is a list of objects
  with `.name` (str) and `.embeddings` (NumPy array, k × 512). `background` is
  an m × 512 NumPy array of strangers' face features.
- `my_guess(model, features) -> (name, confidence)`. `features` is a NumPy
  array of 512 numbers; `name` is a Persona's name or `"Other"`; `confidence`
  is a number from 0 to 1.
- Available data: `d = vr.data.load("A")`. `d.splits["dev"]` has `.features`,
  `.labels` and `.slices` (a dict: slice name → True/False per row).
  Slices: plain, turned, dim, small face, several faces, far, blur,
  sunglasses, mask.

**My stress case:** [e.g. "lighting"]
**My test condition:** [e.g. "A Guide photographed in dim light is still named
at least 80% of the time"]

**Rules for the check:**
1. Write one function `test_<short_name>(my_enroll, my_guess, d)` that uses only
   the contract above and the data in `d`.
2. Deterministic: no randomness, or a fixed seed. The same inputs always give the
   same result.
3. It ends in a plain `assert` with a message a classmate would understand,
   e.g. `assert rate >= 0.8, f"Only {rate:.0%} of dim Guide photos were named"`.
4. Every number in it (like 80%) comes from my condition. If my condition
   doesn't give a number, ask me for one instead of inventing it.
5. Don't train or modify anything except by calling `my_enroll`.
6. Under the code, explain in two sentences what it checks and one way it could
   pass even though my condition is false.
