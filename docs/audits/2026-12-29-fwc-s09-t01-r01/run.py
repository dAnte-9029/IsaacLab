from support import prepare
from model import lock
from review import gate
from census import census,HERE
from synthetic import check
from evaluate import scores
from statistics9 import tables


def main():
    assert __debug__
    check()
    out = HERE/'recomputed'
    out.mkdir()
    w,cs,g,v,loc = prepare()
    assert g[g.mixed].P.all() and g[g.mixed].A.all()
    models = {r.Index:lock(r,cs[r.Index],v[r.Index],g.at[r.Index,'span'],loc)
              for r in w[g.mixed].itertuples()}
    z,sup = gate(w,cs,g,v)
    census(z,out)
    raw = {r.Index:scores(models[r.Index],r,cs[r.Index],loc,sup[r.Index])
           for r in w[z.S].itertuples()}
    from summarize import write
    from identities9 import verify
    results = tables(z,raw)
    verify(out,models,sup,cs,z,results[-1])
    write(out,z,*results)


if __name__=='__main__':
    main()
