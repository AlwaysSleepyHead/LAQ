import re
VERSION='final_channel_integer_v2'
def normalize_integer(s):
 s=s.strip()
 s=re.sub(r'\\(?:,|!|;|quad|qquad)', '', s)
 for _ in range(5):
  s=s.strip().strip('$').strip()
  m=re.fullmatch(r'\\(?:text|mathrm|mathbf|mathit|operatorname)\s*\{(.*)\}',s,re.S)
  if m:s=m[1];continue
  if (s.startswith('{') and s.endswith('}')):s=s[1:-1];continue
  break
 s=s.strip()
 # Pure formatting and direct stated numeric equality only. Never evaluate arithmetic.
 if '=' in s:s=s.rsplit('=',1)[1].strip()
 if not re.fullmatch(r'[+-]?\d+',s):return None
 return int(s)
def extract(text):
 marker='</think>';boundary=text.rfind(marker)
 if boundary<0:return dict(extracted=False,answer=None,reason='NO_FINAL_CHANNEL',boundary=None,candidates=[])
 start=boundary+len(marker);final=text[start:]
 # Match complete balanced boxes; if the last submitted box is incomplete, reject it.
 boxes=[]
 for m in re.finditer(r'(?<![A-Za-z])\\?(?:boxed|fbox)\s*\{',final):
  depth=1;i=m.end()
  while i<len(final) and depth:
   depth+=(final[i]=='{')-(final[i]=='}');i+=1
  expr=final[m.end():i-1] if depth==0 else None
  boxes.append(dict(start=start+m.start(),end=start+i,expression=expr,value=normalize_integer(expr) if expr is not None else None))
 if boxes:
  last=boxes[-1]
  return dict(extracted=last['value'] is not None,answer=last['value'],reason='LAST_FINAL_BOX' if last['value'] is not None else 'FINAL_BOX_NOT_LITERAL_INTEGER',boundary=start,candidates=boxes,evidence=text[last['start']:last['end']])
 # Explicit answer clauses only; no question-specific target search or arbitrary last-number fallback.
 candidates=[]
 pat=r'\b(?:final\s+answer|answer)\s*(?:is|equals|=|:)\s*(?:\*\*)?\s*\$?\s*(?:\\(?:boxed|text|mathrm)\s*\{)?\s*([+-]?\d+)(?!\d|/\d|\.\d)'
 for m in re.finditer(pat,final,re.I):
  rest=final[m.end():m.end()+30]
  if re.match(r'\s*(?:[+*/^=]|\?(?!\w))',rest):continue
  value=int(m[1]);candidates.append(dict(start=start+m.start(),end=start+m.end(),value=value,expression=m[1]))
 vals={c['value'] for c in candidates}
 if candidates:
  ok=len(vals)==1
  return dict(extracted=ok,answer=next(iter(vals)) if ok else None,reason='UNIQUE_FINAL_ANSWER_CLAUSE' if ok else 'CONFLICTING_FINAL_ANSWER_CLAUSES',boundary=start,candidates=candidates,evidence=[text[c['start']:c['end']] for c in candidates])
 clean=re.sub(r'<\|[^>]+\|>','',final).strip().strip('$').strip()
 value=normalize_integer(clean)
 if value is not None:return dict(extracted=True,answer=value,reason='BARE_FINAL_INTEGER',boundary=start,candidates=[],evidence=clean)
 return dict(extracted=False,answer=None,reason='NO_EXPLICIT_FINAL_INTEGER',boundary=start,candidates=[])
