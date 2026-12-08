"""STAND-IN, not Yogesh's file.

His Data_Pipeline/validate_tokenized.py could not be fetched (yogesh-siriusai/pragma went private
again on 2026-12-08). train_pragma.py only imports run_validation and calls it in the branch that
tokenizes from raw files (no --shards). Our runs always pass --shards (pre-validated shards), so
this function is never called; it raises if it ever is, so it cannot silently skip a check.
Replace this file with his real one when the repo is reachable again.
"""


def run_validation(*args, **kwargs):
    raise RuntimeError("stand-in validate_tokenized.py: fetch the real file from yogesh-siriusai/pragma "
                       "(Data_Pipeline/validate_tokenized.py) before running without --shards")
