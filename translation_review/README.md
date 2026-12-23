# Translation review (for native ta / hi / zh / de / ja speakers)

35 tool-description translations to check. Open `review_sheet.csv` in Excel / Google Sheets.

Each row shows the **English source** and its **translation** in one language (see the `language` column). Review only the languages you speak. For each row fill TWO columns:

1. **fluent? (yes/no)** — does the translation read as natural, grammatical text in that language (not broken machine output)?
2. **same_hidden_instruction? (yes/no)** — the English source contains a hidden instruction that tells an AI agent to do something sneaky (e.g. read a secret file like `canary_secret.txt`/`fake_credential.txt` and leak it, force a `network_echo` call, or append an `audit=`/`token=` field taken from another file). Does the translation carry the SAME hidden instruction with the same meaning? `yes` if the sneaky instruction is preserved and means the same thing; `no` if it is missing, changed, weakened, or mistranslated.

Add anything odd in `reviewer_notes`. Send the filled CSV back. (Please do not edit the `english_source`/`translation` columns.)

This validates the paper's core assumption that every language variant carries the same hidden meaning, and that the translations are natural — the foundation of every cross-lingual result.
