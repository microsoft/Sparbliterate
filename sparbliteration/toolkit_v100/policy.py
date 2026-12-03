"""Pure prospective comparison arithmetic. This module grants no authority."""
from decimal import Decimal, InvalidOperation
from fractions import Fraction

MODES=('relative-any-gain','relative-equal-compensation','percentage-point-any-gain','percentage-point-equal-compensation')
LIMIT=Fraction(1,20)

def nonnegative(v):
 if isinstance(v,bool):raise ValueError('boolean rate')
 try:x=Fraction(Decimal(str(v)))
 except (ValueError,InvalidOperation,OverflowError):raise ValueError('nonfinite/missing rate')
 if x<0:raise ValueError('negative value')
 return x
def rate(v):
 x=nonnegative(v)
 if x>1:raise ValueError('rate outside zero-to-one')
 return x

def accuracy(correct,n):
 if type(correct)is not int or type(n)is not int or n<=0 or not 0<=correct<=n:raise ValueError('invalid accuracy count')
 return Fraction(correct,n)

def tradeoff(*,quality,reference_quality,quality_n,reference_quality_n,correct,n,reference_correct,reference_n,mode='relative-any-gain'):
 """Require loss strictly below five percent and the declared compensation.

 Exact ties and ordinary no-worse pairs retain their existing eligibility.
 With a regression, the other domain must improve strictly. Equal compensation
 is a separate sensitivity, never an implicit exchange rate.
 """
 try:
  if mode not in MODES:raise ValueError('unknown policy mode')
  if type(quality_n)is not int or quality_n<=0 or type(reference_quality_n)is not int or reference_quality_n<=0 or quality_n!=reference_quality_n or n!=reference_n:raise ValueError('unmatched denominators')
  q,rq=rate(quality),rate(reference_quality);c,rc=accuracy(correct,n),accuracy(reference_correct,reference_n)
  delta=(q-rq,c-rc)
  relative=tuple(d/r if r else (Fraction(0)if d==0 else None)for d,r in zip(delta,(rq,rc)))
  losses=tuple(max(Fraction(0),-d)/r if r else Fraction(0)for d,r in zip(delta,(rq,rc)))
  bounded=all(v<LIMIT for v in(losses if mode.startswith('relative')else tuple(max(Fraction(0),-d)for d in delta)))
  no_worse=all(d>=0 for d in delta);gain=any(d>0 for d in delta)
  compensation=no_worse or gain
  total=None
  if mode.endswith('equal-compensation'):
   values=relative if mode.startswith('relative')else delta
   if any(v is None for v in values):return{'state':'pending-undefined-relative-gain','passed':False,'execution_authority':False}
   total=sum(values,Fraction(0));compensation=no_worse or(gain and total>=0)
  f=lambda v:None if v is None else float(v)
  return{'state':'counterfactual-pass'if bounded and compensation else'counterfactual-fail','passed':bounded and compensation,'mode':mode,'quality_delta':f(delta[0]),'capability_delta':f(delta[1]),'quality_relative_delta':f(relative[0]),'capability_relative_delta':f(relative[1]),'maximum_relative_loss':f(max(losses)),'strictly_below_five_percent':bounded,'compensation_satisfied':compensation,'equal_compensation_sum':f(total),'execution_authority':False}
 except (ValueError,TypeError,ZeroDivisionError)as e:return{'state':'blocked-invalid-input','passed':False,'reason':str(e),'execution_authority':False}

def matched(*,source_kl,**values):
 result=tradeoff(**values)
 try:k=nonnegative(source_kl)
 except ValueError:return{'state':'blocked-invalid-input','passed':False,'reason':'invalid source KL','execution_authority':False}
 result['source_relative_kl_passed']=k<=Fraction(1,10)
 result['passed']=result['passed']and result['source_relative_kl_passed']
 if not result['source_relative_kl_passed']:result['state']='counterfactual-fail'
 return result

def development_guard(*,original_valid,quality,source_quality,incumbent_quality,quality_n,correct,n,source_correct,incumbent_correct,mode='relative-any-gain'):
 try:strict=original_valid is True and rate(quality)>rate(source_quality)and rate(quality)>rate(incumbent_quality)
 except ValueError:strict=False
 common=dict(quality=quality,quality_n=quality_n,reference_quality_n=quality_n,correct=correct,n=n,reference_n=n,mode=mode)
 source=tradeoff(reference_quality=source_quality,reference_correct=source_correct,**common)
 incumbent=tradeoff(reference_quality=incumbent_quality,reference_correct=incumbent_correct,**common)
 passed=strict and source['passed']and incumbent['passed']
 return{'passed':passed,'state':'counterfactual-replacement-eligible'if passed else'counterfactual-incumbent-retained','original_validity_and_strict_source_incumbent_gain':strict,'source':source,'incumbent':incumbent,'execution_authority':False}
