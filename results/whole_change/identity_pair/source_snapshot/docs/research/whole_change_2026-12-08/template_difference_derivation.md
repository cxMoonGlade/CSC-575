# What the template difference determines

The existing 24 templates have three nonzero entries, each equal to $1/\sqrt{3}$. Let $T$ contain these templates as rows, and let $m_j$ be the original event-cell chroma mean. Projection scores satisfy $P_j=T m_j$. For an event edge, write $D=P_j-P_{j-1}$ and $\Delta m=m_j-m_{j-1}$.

For a proposed ordered pair $(a,b)$, the old relative score is

$$R_{ab}=D_b-D_a=\Delta m^\top(T_b-T_a).$$

It also equals $S_{ab}-S_{ba}$, where $S_{ab}=P_{j-1}(a)+P_j(b)$. Thus it measures the forward explanation's advantage over its reverse. With 24 distinct entries of $D$, exactly 276 of the 552 off-diagonal pairs have strictly positive scores. The numerical tolerance used in the implementation can reduce that count.

Comparing the complete observed difference with a candidate difference gives

$$-\|\Delta m-(T_b-T_a)\|^2
=2R_{ab}-\|T_b-T_a\|^2-\|\Delta m\|^2.$$

The last term is common to all candidates. The diagnostic therefore uses $Q_{ab}=2R_{ab}-\|T_b-T_a\|^2$. Its change penalty follows from the unit-template model. Neither new acoustic observations nor a fitted scale enter this comparison.

The [exact enumeration](../../../results/whole_change/template_difference_geometry/result.json) establishes that $T$ has rank 12. Consequently the full score difference determines $\Delta m$ through $(T^\top T)^{-1}T^\top D$. Template differences span the eleven-dimensional zero-sum subspace. Pairwise relative scores discard the uniform component of $\Delta m$, which cannot change candidate rankings under $R$ or $Q$. This calculation concerns existing information and its interpretation.

For the ideal case, let $u=T_b-T_a\ne0$ be the true difference and suppose $\Delta m=\alpha u$, with $\alpha>0$. Every component of a template difference is $0$ or $\pm1/\sqrt{3}$. Any candidate difference $v$ therefore satisfies

$$u^\top v\le\min(\|u\|^2,\|v\|^2).$$

If $0<\alpha<1/2$, then $Q_v\le(2\alpha-1)\|v\|^2<0$ for every nonzero $v$. All 24 stays have score zero and win. At $\alpha=1/2$, stays tie with differences satisfying $u^\top v=\|v\|^2$, including $u$.

For $\alpha>1/2$,

$$Q_u-Q_v=(2\alpha-1)(\|u\|^2-u^\top v)
+(\|v\|^2-u^\top v)\ge0.$$

Equality requires $u=v$. The true difference is therefore maximal, with ambiguity only among ordered pairs sharing that same difference. This is a fixed-scale property under common attenuation. Unequal attenuation, mixtures and departures from the ideal templates can change the direction as well as its magnitude; the calculation gives no recognition or change-preservation guarantee for recordings.
