"""Opt-in submission stopping; never inspects gold or changes model logits."""
import re


class FinalAnswerSubmissionStopper:
    def __init__(self, think_end_id):
        self.think_end_id = think_end_id
        self.in_final = False
        self.text = ''

    def feed(self, new_ids, tokenizer):
        if not self.in_final:
            if self.think_end_id not in new_ids:
                return False
            new_ids = new_ids[new_ids.index(self.think_end_id)+1:]
            self.in_final = True
        # No history decoding during thinking. Bounded CPU text after think-end.
        self.text = (self.text + tokenizer.decode(new_ids, skip_special_tokens=False))[-4096:]
        for m in re.finditer(r'\\boxed\s*\{\s*([0-9]{1,3})\s*\}', self.text):
            prefix = re.split(r'(?<=[.!?])\s+|\n\n', self.text[:m.start()])[-1]
            if re.search(r'\b(if|unless|suppose|maybe|not|example)\b', prefix, re.I):
                continue
            return True
        return False
