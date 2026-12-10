"""Endpoint design calculations. All rates in this module are planning assumptions."""
import math
from scipy.stats import binom, norm
import numpy as np
from scripts.phase5b_controls import save,OUT


def mcnemar_power(n, gain=.15, loss=.05):
    d=np.arange(n+1)
    tail=binom.ppf(.025,d,.5).astype(int)
    tail-=binom.cdf(tail,d,.5)>.025
    p=gain/(gain+loss)
    reject=binom.cdf(tail,d,p)+binom.sf(d-tail-1,d,p)
    return float(binom.pmf(d,n,gain+loss) @ reject)


def main():
    n=next(i for i in range(2,501) if mcnemar_power(i)>=.8)
    alpha=.05
    target=.05
    precision=lambda level,error:math.ceil(norm.ppf(1-(1-level)/2)**2*.25/error**2)
    save(OUT/"design.json",dict(paired=dict(gain=.15,loss=.05,alpha=alpha,power=mcnemar_power(n),families=n),
        recall_per_editor=precision(.95,.10),four_editor_bonferroni_per_editor=precision(1-alpha/4,.10),
        benign_zero_fp=math.ceil(math.log(alpha)/math.log(1-target)),
        localization_paired=dict(sd_difference=.25,target_halfwidth=.05,families=math.ceil((norm.ppf(.975)*.25/.05)**2)),
        selective=dict(coverage_assumed=.6,accepted_required=59,expected_families=math.ceil(59/.6),
                       families_for_95pct_chance=next(n for n in range(59,301) if binom.sf(58,n,.6)>=.95)),
        dependence=dict(variants=3,assumed_icc=.5,design_effect=2)))
if __name__=="__main__":
    main()
