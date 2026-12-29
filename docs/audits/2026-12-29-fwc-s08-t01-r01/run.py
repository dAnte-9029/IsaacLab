"""One offline pass, writing only anonymous tables to a new directory."""
from gate import HERE, prepare, audit
from bounds import support, bounds, save
from score import evaluate
from report import summarize, supplementary
from check import synthetic, verify


def main():
    assert __debug__
    synthetic()
    out = HERE/'recomputed'
    out.mkdir(exist_ok=False)
    s,loc,hist = prepare()
    z = audit(s,loc,hist)
    support(z,hist,out)
    m = bounds(z,out)
    df,axes,sig = evaluate(s,z,hist)
    results = summarize(m,df,axes,sig) | supplementary(m,df,axes)
    verify(m,df,results)
    for k,v in results.items():
        save(v,k,out)


if __name__=='__main__':
    main()
