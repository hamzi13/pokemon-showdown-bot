# Code style for this project (read before writing any code)

The people who own this code are 2nd-year students. They must be able to read every line, explain it in a viva, and check it themselves. **Readable beats clever, always.** If a beginner would have to look something up, write it the simple way instead.

## Write it like this
- Plain `for` loops and `if` / `else`. Three clear lines are better than one clever line.
- Short functions with one job each and a clear name (`count_alive_pokemon`, not `_cap`).
- Full-word variable names: `observer`, `opponent_choice`, `battle_id` (not `obs`, `oc`, `bid`).
- At the top of every file: a docstring of 3 to 6 plain-English lines saying what the file does, what goes in, and what comes out.
- A short plain-English comment above each block that says **what** it does and **why** (not just restating the code).
- Use plain dicts and lists. Print simple progress messages (`Processed 5000 / 35183 battles`).
- Standard library + the packages already in `requirements.txt` only.
- Keep files short (aim for under ~150 lines). If a file gets long, split it into clearly named functions, not into tricks.

## Avoid these (unless the user explicitly asks)
- Type hints (`def f(x: int) -> Dict[str, Any]`), `typing` imports, dataclasses, decorators.
- `lambda`, `map` / `filter`, nested or long list/dict comprehensions (a short one-line comprehension like `[m.id for m in moves]` is fine).
- `collections.Counter` / `defaultdict` / `dict.setdefault` tricks: use a normal dict and an `if` check.
- Multiprocessing / threads / `ProcessPoolExecutor` / async. Slower but simple is fine (a few minutes is OK).
- Classes, unless the library requires one (for example a poke-env `Player`).
- Leading-underscore "private" names, `*args` / `**kwargs`, walrus `:=`, chained ternaries.
- Silent `try/except` that hides errors. If something can fail, catch only that error and count or print it.

## When you finish
- Say in 3 to 5 plain sentences how the file works, top to bottom.
- Mention anything you had to do that is NOT obvious, and why.
