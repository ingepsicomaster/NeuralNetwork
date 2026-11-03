Which of these is a correct vectorized implementation of forward propagation for layer $l$, where $1 \leq l \leq L$?

- A. $Z^{[l]} = W^{[l]} A^{[l]} + b^{[l]}$, $\quad A^{[l+1]} = g^{[l]}(Z^{[l]})$
- B. $Z^{[l]} = W^{[l-1]} A^{[l]} + b^{[l-1]}$, $\quad A^{[l]} = g^{[l]}(Z^{[l]})$
- C. $Z^{[l]} = W^{[l]} A^{[l-1]} + b^{[l]}$, $\quad A^{[l]} = g^{[l]}(Z^{[l]})$
- D. $Z^{[l]} = W^{[l]} A^{[l]} + b^{[l]}$, $\quad A^{[l+1]} = g^{[l+1]}(Z^{[l]})$
