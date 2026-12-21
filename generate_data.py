"""
Generate the synthetic customer churn dataset used in this capstone.
This is simulated data, not records from a real company or people.
"""
import numpy as np
import pandas as pd
from pathlib import Path

def generate(n=6000, seed=42):
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 73, n)
    monthly_charges = np.clip(rng.normal(72, 22, n), 18, 150).round(2)
    support_tickets = np.clip(rng.poisson(1.25, n), 0, 9)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[.56,.26,.18])
    internet = rng.choice(["Fiber", "DSL", "None"], n, p=[.48,.37,.15])
    payment = rng.choice(["Electronic check", "Credit card", "Bank transfer", "Mailed check"], n,
                         p=[.34,.24,.27,.15])
    autopay = rng.binomial(1,.48,n); paperless = rng.binomial(1,.62,n)
    senior = rng.binomial(1,.18,n); dependents = rng.binomial(1,.30,n)
    satisfaction = np.clip(np.rint(rng.normal(3.4,1.0,n)-.22*support_tickets),1,5).astype(int)
    logit = (-1.55 + 1.05*(contract=="Month-to-month") - .55*(contract=="Two year")
             - .018*tenure + .012*(monthly_charges-70) + .24*support_tickets
             + .38*(payment=="Electronic check") - .42*autopay + .30*(internet=="Fiber")
             + .38*(satisfaction<=2) + .22*senior - .18*dependents + .16*paperless)
    p = 1/(1+np.exp(-logit))
    churn = rng.binomial(1,p)
    return pd.DataFrame({
        "tenure_months":tenure, "monthly_charges":monthly_charges,
        "support_tickets_90d":support_tickets, "contract_type":contract,
        "internet_service":internet, "payment_method":payment, "autopay_enabled":autopay,
        "paperless_billing":paperless, "senior_citizen":senior, "has_dependents":dependents,
        "satisfaction_score":satisfaction, "churn":churn
    })

if __name__ == "__main__":
    out=Path(__file__).resolve().parents[1]/"data/raw/customer_churn_synthetic.csv"
    out.parent.mkdir(parents=True,exist_ok=True)
    generate().to_csv(out,index=False)
    print(f"Wrote {out}")
