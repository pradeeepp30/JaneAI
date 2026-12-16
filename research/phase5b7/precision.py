"""Endpoint-specific independent-family planning. No development sample becomes independent."""
import math
from scipy.stats import binom,norm
from .evidence import save


def fixed_policy_power(limit,true_rate,power=.90,alpha=.05):
    for n in range(1,10001):
        k=int(binom.ppf(alpha,n,limit))
        if binom.cdf(k,n,limit)>alpha:k-=1
        achieved=float(binom.cdf(k,n,true_rate))
        if achieved>=power:
            return dict(n=n,max_events=k,power=achieved)
    raise ValueError("sample-size search bound exceeded")


def main():
    save("precision.json",dict(
        alpha=.05,unit="independent connected family",zero_event_one_sided={
            str(p):math.ceil(math.log(.05)/math.log(1-p)) for p in (.01,.02,.05)},
        primary_fpr=dict(null=.05,design_rate=.01,**fixed_policy_power(.05,.01)),
        secondary_fpr=[dict(null=p,design_rate=q,**fixed_policy_power(p,q)) for p,q in [(.02,.005),(.01,.002)]],
        sensitivity=dict(design_rate=.8,halfwidth=.075,n=math.ceil(norm.ppf(.975)**2*.8*.2/.075**2),
                         conservative_n=math.ceil(norm.ppf(.975)**2*.25/.075**2),method="normal approximation; Wilson interval for reporting"),
        spatial_power=[dict(delta=.03,sd=sd,n=math.ceil(((norm.ppf(.975)+norm.ppf(.8))*sd/.03)**2))
                       for sd in (.10,.20)],spatial_method="paired mean IoU, two-sided 5% alpha, 80% power under planning SD",
        fit=dict(min_positive=120,min_negative=120,reason="design floor for five base features, not a power guarantee"),
        threshold=dict(min_positive=120,min_negative=120,reason="disjoint operating search only; fixed-policy bounds do not apply here")))


if __name__=="__main__":
    main()
