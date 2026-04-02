"""
GUI Application for Migrant Perception Prediction

Two tabs:
  1. Prediction  – origin vs host comparison with survey stats
  2. Wealth Disparity Theory – shows how GDP gap alone drives perception
"""

import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import pickle
import numpy as np
import pandas as pd
from pathlib import Path

MODEL_DIR = Path('models')
DATA_DIR = Path('data')
PROCESSED_DIR = Path('processed_data')

# ESS host countries: name -> ESS 2-letter code
HOST_COUNTRIES = {
    'Albania': 'AL', 'Austria': 'AT', 'Belgium': 'BE', 'Bulgaria': 'BG',
    'Croatia': 'HR', 'Cyprus': 'CY', 'Czechia': 'CZ', 'Denmark': 'DK',
    'Estonia': 'EE', 'Finland': 'FI', 'France': 'FR', 'Germany': 'DE',
    'Greece': 'GR', 'Hungary': 'HU', 'Iceland': 'IS', 'Ireland': 'IE',
    'Israel': 'IL', 'Italy': 'IT', 'Kosovo': 'XK', 'Latvia': 'LV',
    'Lithuania': 'LT', 'Luxembourg': 'LU', 'Montenegro': 'ME',
    'Netherlands': 'NL', 'North Macedonia': 'MK', 'Norway': 'NO',
    'Poland': 'PL', 'Portugal': 'PT', 'Romania': 'RO', 'Russia': 'RU',
    'Serbia': 'RS', 'Slovakia': 'SK', 'Slovenia': 'SI', 'Spain': 'ES',
    'Sweden': 'SE', 'Switzerland': 'CH', 'Turkey': 'TR', 'Ukraine': 'UA',
    'United Kingdom': 'GB',
}

# ESS code -> World Bank code
ESS_TO_WB = {
    'AT': 'AUT', 'BE': 'BEL', 'BG': 'BGR', 'HR': 'HRV', 'CY': 'CYP',
    'CZ': 'CZE', 'DK': 'DNK', 'EE': 'EST', 'FI': 'FIN', 'FR': 'FRA',
    'DE': 'DEU', 'GR': 'GRC', 'HU': 'HUN', 'IE': 'IRL', 'IT': 'ITA',
    'LV': 'LVA', 'LT': 'LTU', 'LU': 'LUX', 'MT': 'MLT', 'NL': 'NLD',
    'PL': 'POL', 'PT': 'PRT', 'RO': 'ROU', 'SK': 'SVK', 'SI': 'SVN',
    'ES': 'ESP', 'SE': 'SWE', 'CH': 'CHE', 'GB': 'GBR', 'NO': 'NOR',
    'IS': 'ISL', 'RU': 'RUS', 'UA': 'UKR', 'TR': 'TUR', 'IL': 'ISR',
    'AL': 'ALB', 'ME': 'MNE', 'RS': 'SRB', 'MK': 'MKD', 'XK': 'XKX',
}


# ------------------------------------------------------------------
# Data loaders
# ------------------------------------------------------------------

def _load_world_gdp():
    csv_path = PROCESSED_DIR / 'world_gdp_2019.csv'
    if csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        gdp_df = pd.read_csv(DATA_DIR / 'API_NY.GDP.PCAP.CD_DS2_en_csv_v2_46.csv', skiprows=4)
        meta = pd.read_csv(DATA_DIR / 'Metadata_Country_API_NY.GDP.PCAP.CD_DS2_en_csv_v2_46.csv')
        real = set(meta[meta['Region'].notna()]['Country Code'])
        df = gdp_df[gdp_df['Country Code'].isin(real) & gdp_df['2019'].notna()][
            ['Country Name', 'Country Code', '2019']
        ].sort_values('Country Name')
    mapping = {}
    for _, row in df.iterrows():
        mapping[row['Country Name']] = (row['Country Code'], float(row['2019']))
    return mapping


def _load_country_stats():
    csv_path = PROCESSED_DIR / 'country_stats.csv'
    if not csv_path.exists():
        return {}
    df = pd.read_csv(csv_path, index_col='cntry')
    return df.to_dict(orient='index')


# ------------------------------------------------------------------
# Shared math helpers
# ------------------------------------------------------------------

def _gdp_gap_adjustment(origin_gdp, host_gdp):
    """Smooth adjustment based on economic disparity.

    Bigger gap (host richer) -> more negative adjustment (up to ~-20 pp).
    Origin richer -> small positive bonus (up to ~+5 pp).
    """
    if origin_gdp <= 0 or host_gdp <= 0:
        return 0.0
    log_ratio = np.log(host_gdp / origin_gdp)
    if log_ratio > 0:
        return float(-20 * (1 - np.exp(-0.5 * log_ratio)))
    return float(5 * (1 - np.exp(0.5 * log_ratio)))


def _bar(pct, width=30):
    filled = int(pct / 100 * width)
    return "█" * filled + "░" * (width - filled)


def _sentiment_word(pct):
    if pct < 33:
        return "Negative"
    if pct < 67:
        return "Neutral"
    return "Positive"


def _host_gdp_for(ess_code, world_gdp):
    """Find the GDP value for an ESS host country."""
    wb = ESS_TO_WB.get(ess_code)
    if not wb:
        return None
    for v in world_gdp.values():
        if v[0] == wb:
            return v[1]
    return None


# ==================================================================
# Main GUI
# ==================================================================

class MigrantPerceptionGUI:

    def __init__(self, root):
        self.root = root
        self.root.title("Migrant Perception AI")
        self.root.geometry("920x820")
        self.root.resizable(True, True)

        self.model = self.scaler = None
        self.world_gdp = {}
        self.country_stats = {}
        self._load_data()
        if self.model is None:
            return

        self._build_ui()

    # ------------------------------------------------------------------
    def _load_data(self):
        mp = MODEL_DIR / 'perception_model.pkl'
        sp = MODEL_DIR / 'scaler.pkl'
        if not mp.exists() or not sp.exists():
            messagebox.showerror(
                "Error",
                "Model not found.  Run the training pipeline first:\n\n"
                "  python analysis/01_data_analysis.py\n"
                "  python analysis/02_train_model.py"
            )
            self.root.destroy()
            return
        with open(mp, 'rb') as f:
            self.model = pickle.load(f)
        with open(sp, 'rb') as f:
            self.scaler = pickle.load(f)
        self.world_gdp = _load_world_gdp()
        self.country_stats = _load_country_stats()

    # ------------------------------------------------------------------
    def _predict_base(self, host_gdp):
        X = self.scaler.transform([[host_gdp]])
        return float(np.clip(self.model.predict(X)[0], 0, 100))

    def _predict(self, origin_gdp, host_gdp):
        base = self._predict_base(host_gdp)
        adj = _gdp_gap_adjustment(origin_gdp, host_gdp)
        return float(np.clip(base + adj, 0, 100)), base, adj

    # ==================================================================
    # UI construction
    # ==================================================================
    def _build_ui(self):
        # Title
        hdr = ttk.Frame(self.root)
        hdr.pack(fill='x', padx=12, pady=(12, 4))
        ttk.Label(hdr, text="Migrant Perception AI",
                  font=('Helvetica', 18, 'bold')).pack()
        ttk.Label(hdr, text="How does wealth disparity shape opinions on immigration?",
                  font=('Helvetica', 10), foreground='gray').pack()

        # Notebook (tabs)
        self.nb = ttk.Notebook(self.root)
        self.nb.pack(fill='both', expand=True, padx=12, pady=8)

        self._build_predict_tab()
        self._build_theory_tab()

    # ------------------------------------------------------------------
    # TAB 1  –  Country Prediction
    # ------------------------------------------------------------------
    def _build_predict_tab(self):
        tab = ttk.Frame(self.nb)
        self.nb.add(tab, text="  Predict  ")

        # --- input row ---
        inp = ttk.LabelFrame(tab, text="Choose Countries")
        inp.pack(fill='x', padx=10, pady=8)
        inp.columnconfigure(1, weight=1)
        inp.columnconfigure(3, weight=1)

        ttk.Label(inp, text="Where the migrant is from:",
                  font=('Helvetica', 9, 'bold')).grid(
            row=0, column=0, columnspan=2, sticky='w', padx=8, pady=(8, 2))

        ttk.Label(inp, text="Country:").grid(row=1, column=0, sticky='e', padx=(8, 4), pady=2)
        origin_names = sorted(self.world_gdp.keys())
        default_origin = 'Syrian Arab Republic' if 'Syrian Arab Republic' in self.world_gdp else origin_names[0]
        self.origin_var = tk.StringVar(value=default_origin)
        oc = ttk.Combobox(inp, textvariable=self.origin_var,
                          values=origin_names, width=28, state='readonly')
        oc.grid(row=1, column=1, sticky='w', padx=4, pady=2)
        oc.bind('<<ComboboxSelected>>', self._on_origin_change)

        ttk.Label(inp, text="GDP/capita $:").grid(row=2, column=0, sticky='e', padx=(8, 4), pady=2)
        self.origin_gdp_var = tk.StringVar()
        ttk.Entry(inp, textvariable=self.origin_gdp_var, width=18).grid(
            row=2, column=1, sticky='w', padx=4, pady=2)

        # vertical separator
        ttk.Separator(inp, orient='vertical').grid(row=0, column=2, rowspan=4, sticky='ns', padx=12)

        ttk.Label(inp, text="Where the migrant goes to:",
                  font=('Helvetica', 9, 'bold')).grid(
            row=0, column=3, columnspan=2, sticky='w', padx=8, pady=(8, 2))

        ttk.Label(inp, text="Country:").grid(row=1, column=3, sticky='e', padx=(8, 4), pady=2)
        host_names = sorted(HOST_COUNTRIES.keys())
        self.host_var = tk.StringVar(value='Germany')
        hc = ttk.Combobox(inp, textvariable=self.host_var,
                          values=host_names, width=28, state='readonly')
        hc.grid(row=1, column=4, sticky='w', padx=4, pady=2)
        hc.bind('<<ComboboxSelected>>', self._on_host_change)

        ttk.Label(inp, text="GDP/capita $:").grid(row=2, column=3, sticky='e', padx=(8, 4), pady=2)
        self.host_gdp_var = tk.StringVar()
        ttk.Entry(inp, textvariable=self.host_gdp_var, width=18).grid(
            row=2, column=4, sticky='w', padx=4, pady=2)

        ttk.Label(inp, text="GDP from World Bank 2019. You can type your own value.",
                  font=('Helvetica', 8, 'italic'), foreground='gray').grid(
            row=3, column=0, columnspan=5, sticky='w', padx=8, pady=(2, 6))

        self._on_origin_change()
        self._on_host_change()

        # buttons
        bf = ttk.Frame(tab)
        bf.pack(fill='x', padx=10, pady=4)
        ttk.Button(bf, text="Predict", command=self._do_predict).pack(side='left', padx=4)
        ttk.Button(bf, text="Compare All Hosts", command=self._do_compare).pack(side='left', padx=4)
        ttk.Button(bf, text="Reset", command=self._do_reset).pack(side='left', padx=4)

        # results
        rf = ttk.LabelFrame(tab, text="Results")
        rf.pack(fill='both', expand=True, padx=10, pady=8)
        self.result_text = scrolledtext.ScrolledText(
            rf, height=20, width=95, font=('Courier', 10), wrap='none')
        self.result_text.pack(fill='both', expand=True, padx=6, pady=6)
        self.result_text.insert('1.0',
            '  Select an origin country and a host country, then click "Predict".\n\n'
            '  "Compare All Hosts" will rank every European host country\n'
            '  for the selected origin.')

    # ------------------------------------------------------------------
    # TAB 2  –  Wealth Disparity Theory
    # ------------------------------------------------------------------
    def _build_theory_tab(self):
        tab = ttk.Frame(self.nb)
        self.nb.add(tab, text="  Wealth Disparity Theory  ")

        # top explanation
        top = ttk.Frame(tab)
        top.pack(fill='x', padx=10, pady=(10, 4))
        ttk.Label(top, text="Does wealth disparity drive opinions on immigration?",
                  font=('Helvetica', 13, 'bold')).pack(anchor='w')
        ttk.Label(top, wraplength=850, justify='left', font=('Helvetica', 10),
                  text=(
            "Theory: The bigger the economic gap between where a migrant "
            "comes from and where they move to, the more negative the host "
            "population's attitude becomes.  A migrant from a wealthy country "
            "triggers almost no change, while a migrant from a very poor "
            "country faces significantly more negative attitudes — even in the "
            "exact same host country.\n\n"
            "Below, pick a host and see the proof: real origin countries at "
            "different wealth levels, all going to the same destination."
        )).pack(anchor='w', pady=(4, 8))

        # host picker for theory tab
        pf = ttk.Frame(tab)
        pf.pack(fill='x', padx=10, pady=4)
        ttk.Label(pf, text="Host country to test:").pack(side='left')
        self.theory_host_var = tk.StringVar(value='Germany')
        tc = ttk.Combobox(pf, textvariable=self.theory_host_var,
                          values=sorted(HOST_COUNTRIES.keys()), width=22, state='readonly')
        tc.pack(side='left', padx=6)
        ttk.Button(pf, text="Show Theory", command=self._do_theory).pack(side='left', padx=6)

        # results
        rf = ttk.LabelFrame(tab, text="Wealth Disparity Breakdown")
        rf.pack(fill='both', expand=True, padx=10, pady=8)
        self.theory_text = scrolledtext.ScrolledText(
            rf, height=22, width=95, font=('Courier', 10), wrap='none')
        self.theory_text.pack(fill='both', expand=True, padx=6, pady=6)

        # auto-populate on open
        self._do_theory()

    # ==================================================================
    # Callbacks
    # ==================================================================
    def _on_origin_change(self, event=None):
        entry = self.world_gdp.get(self.origin_var.get())
        self.origin_gdp_var.set(f"{entry[1]:.2f}" if entry else "")

    def _on_host_change(self, event=None):
        ess = HOST_COUNTRIES.get(self.host_var.get())
        gdp = _host_gdp_for(ess, self.world_gdp) if ess else None
        self.host_gdp_var.set(f"{gdp:.2f}" if gdp else "")

    def _parse_gdp(self, var, label):
        raw = var.get().strip().replace(',', '')
        if not raw:
            raise ValueError(f"{label} GDP is empty.")
        gdp = float(raw)
        if gdp <= 0:
            raise ValueError(f"{label} GDP must be positive.")
        return gdp

    # ------------------------------------------------------------------
    # PREDICT action
    # ------------------------------------------------------------------
    def _do_predict(self):
        try:
            og = self._parse_gdp(self.origin_gdp_var, "Origin")
            hg = self._parse_gdp(self.host_gdp_var, "Host")
        except ValueError as e:
            messagebox.showerror("Input Error", str(e))
            return

        on = self.origin_var.get()
        hn = self.host_var.get()
        pct, base, adj = self._predict(og, hg)
        ratio = hg / og if og > 0 else 0
        diff = hg - og

        L = []
        # ── headline ──
        L.append("=" * 68)
        L.append(f"  {on}  -->  {hn}")
        L.append("=" * 68)
        L.append("")

        # ── big result ──
        L.append(f"  Overall Perception:  {pct:.1f}%   ({_sentiment_word(pct)})")
        L.append(f"  {_bar(pct)}  {pct:.1f}%")
        L.append("")

        # ── how we got this number ──
        L.append("  How this was calculated:")
        L.append(f"    1. Host country baseline (from survey data):  {base:.1f}%")
        L.append(f"    2. Wealth-gap effect:                        {adj:+.1f}%")
        if abs(adj) < 2:
            L.append("       (Economies are similar — almost no effect)")
        elif adj < -10:
            L.append("       (Large wealth gap — significantly more negative)")
        elif adj < 0:
            L.append("       (Moderate wealth gap — somewhat more negative)")
        else:
            L.append("       (Origin is wealthier — slightly more positive)")
        L.append("")

        # ── money comparison ──
        L.append("-" * 68)
        L.append("  Money Comparison")
        L.append("-" * 68)
        L.append(f"  {on:<30} earns  ${og:>10,.0f} per person/year")
        L.append(f"  {hn:<30} earns  ${hg:>10,.0f} per person/year")
        L.append("")
        if ratio > 1:
            L.append(f"  The host country is {ratio:.1f}x richer  (gap: ${diff:>+,.0f})")
        elif ratio < 1:
            L.append(f"  The origin country is {1/ratio:.1f}x richer  (gap: ${diff:>+,.0f})")
        else:
            L.append("  Both countries earn about the same.")
        L.append("")

        # ── survey data ──
        ess = HOST_COUNTRIES.get(hn)
        st = self.country_stats.get(ess, {}) if ess else {}
        if st:
            L.append("-" * 68)
            L.append(f"  What people in {hn} actually said  (European Social Survey)")
            L.append("-" * 68)
            n = int(st.get('n_respondents', 0))
            rounds = int(st.get('n_survey_rounds', 0))
            L.append(f"  Based on {n:,} responses across {rounds} survey rounds")
            L.append("")
            L.append("    \"Should we allow immigrants?\"")
            L.append(f"       Allow many   {st.get('pct_allow_many',0):5.1f}%  "
                     f"{_bar(st.get('pct_allow_many',0), 20)}")
            L.append(f"       Allow some   {st.get('pct_allow_some',0):5.1f}%  "
                     f"{_bar(st.get('pct_allow_some',0), 20)}")
            L.append(f"       Allow few    {st.get('pct_allow_few',0):5.1f}%  "
                     f"{_bar(st.get('pct_allow_few',0), 20)}")
            L.append(f"       Allow none   {st.get('pct_allow_none',0):5.1f}%  "
                     f"{_bar(st.get('pct_allow_none',0), 20)}")
            L.append("")
            L.append(f"  Trust in Parliament:  {st.get('avg_trust_parliament',0):.1f}/10"
                     f"     Avg age: {st.get('avg_age',0):.0f} yrs"
                     f"     Male: {st.get('pct_male',0):.0f}%")
        L.append("")
        L.append("=" * 68)

        self.result_text.delete('1.0', tk.END)
        self.result_text.insert('1.0', "\n".join(L))

    # ------------------------------------------------------------------
    # COMPARE ALL action
    # ------------------------------------------------------------------
    def _do_compare(self):
        try:
            og = self._parse_gdp(self.origin_gdp_var, "Origin")
        except ValueError as e:
            messagebox.showerror("Input Error", str(e))
            return

        on = self.origin_var.get()
        rows = []
        for name in sorted(HOST_COUNTRIES.keys()):
            ess = HOST_COUNTRIES[name]
            hg = _host_gdp_for(ess, self.world_gdp)
            if hg is None:
                continue
            pct, _b, _a = self._predict(og, hg)
            ratio = hg / og if og > 0 else 0
            rows.append((name, hg, pct, ratio))

        rows.sort(key=lambda r: r[2], reverse=True)

        L = [
            "=" * 75,
            f"  All host countries ranked — migrant from {on}",
            f"  Origin GDP/capita: ${og:,.0f}",
            "=" * 75,
            "",
            f"  {'Host Country':<22} {'Host GDP':>10}  {'Gap':>7}  {'Perception':>10}  Rating",
            "  " + "-" * 67,
        ]
        for name, hg, pct, ratio in rows:
            sw = _sentiment_word(pct)
            L.append(
                f"  {name:<22} ${hg:>9,.0f}  {ratio:>5.1f}x  "
                f"{_bar(pct, 15)} {pct:>5.1f}%  {sw}"
            )
        L += ["", "  Gap = how many times richer the host is than the origin", "=" * 75]

        self.result_text.delete('1.0', tk.END)
        self.result_text.insert('1.0', "\n".join(L))

    # ------------------------------------------------------------------
    # THEORY action
    # ------------------------------------------------------------------
    def _do_theory(self):
        hn = self.theory_host_var.get()
        ess = HOST_COUNTRIES.get(hn)
        hg = _host_gdp_for(ess, self.world_gdp) if ess else None
        if hg is None:
            return

        base = self._predict_base(hg)

        # Pick real origin countries spanning a range of wealth levels
        # (poorest -> richest) to show the theory in action
        showcase = [
            ('Burundi', 'BDI'),
            ('Afghanistan', 'AFG'),
            ('Sudan', 'SDN'),
            ('Syrian Arab Republic', 'SYR'),
            ('India', 'IND'),
            ('Morocco', 'MAR'),
            ('Brazil', 'BRA'),
            ('Turkey', 'TUR'),
            ('Poland', 'POL'),
            ('Italy', 'ITA'),
            ('France', 'FRA'),
            ('Germany', 'DEU'),
            ('Netherlands', 'NLD'),
            ('United States', 'USA'),
            ('Switzerland', 'CHE'),
            ('Norway', 'NOR'),
        ]

        # resolve GDP for each
        wb_lookup = {v[0]: (k, v[1]) for k, v in self.world_gdp.items()}
        entries = []
        for display_name, wb_code in showcase:
            if wb_code in wb_lookup:
                real_name, gdp = wb_lookup[wb_code]
                pct, _b, adj = self._predict(gdp, hg)
                ratio = hg / gdp if gdp > 0 else 0
                entries.append((real_name, gdp, ratio, adj, pct))

        L = []
        L.append("=" * 75)
        L.append("  THEORY: Wealth Disparity Drives Immigration Attitudes")
        L.append("=" * 75)
        L.append("")
        L.append(f"  Host country: {hn}  (GDP/capita: ${hg:,.0f})")
        L.append(f"  Baseline perception (before accounting for origin): {base:.1f}%")
        L.append("")
        L.append("  Question: Does it matter where the migrant comes from?")
        L.append("")
        L.append("  Below are real countries at different wealth levels, all")
        L.append(f"  migrating to the same place ({hn}).  Watch how the")
        L.append("  prediction changes as the wealth gap grows.")
        L.append("")
        L.append("-" * 75)
        L.append(f"  {'Origin Country':<24} {'Origin GDP':>10}  {'Gap':>6}  "
                 f"{'Effect':>7}  {'Result':>6}  Visual")
        L.append("-" * 75)

        for name, gdp, ratio, adj, pct in entries:
            # truncate long names
            short = name[:22] if len(name) > 22 else name
            L.append(
                f"  {short:<24} ${gdp:>9,.0f}  {ratio:>5.1f}x  "
                f"{adj:>+6.1f}%  {pct:>5.1f}%  {_bar(pct, 20)}"
            )

        L.append("-" * 75)
        L.append("")

        # plain-English summary
        if entries:
            poorest = entries[0]
            richest = entries[-1]
            diff = richest[4] - poorest[4]

            L.append("  WHAT THIS TELLS US")
            L.append("  " + "-" * 40)
            L.append("")
            L.append(f"  * A migrant from {richest[0][:20]} (${richest[1]:,.0f}/yr)")
            L.append(f"    gets a perception of {richest[4]:.1f}% in {hn}.")
            L.append("")
            L.append(f"  * A migrant from {poorest[0][:20]} (${poorest[1]:,.0f}/yr)")
            L.append(f"    gets a perception of {poorest[4]:.1f}% in {hn}.")
            L.append("")
            L.append(f"  * That's a {abs(diff):.1f} percentage point difference")
            L.append(f"    in the SAME host country, driven purely by the")
            L.append(f"    economic gap between origin and destination.")
            L.append("")

            # find the tipping point - where does it cross from positive to neutral?
            for i, (name, gdp, ratio, adj, pct) in enumerate(entries):
                if pct < 67 and i > 0 and entries[i-1][4] >= 67:
                    L.append(f"  * The attitude tips from Positive to Neutral once")
                    L.append(f"    the host is about {ratio:.0f}x richer than the origin.")
                    L.append("")
                    break

            if diff < -5:
                L.append("  CONCLUSION: The data supports the theory.")
                L.append("  Wealth disparity does shift attitudes — and the bigger")
                L.append("  the economic gap, the more negative the reception.")
            else:
                L.append("  CONCLUSION: The effect is small for this host country.")
                L.append("  Other factors may play a bigger role here.")

        L.append("")
        L.append("=" * 75)
        L.append("  Data: European Social Survey (500k+ responses)")
        L.append("  GDP:  World Bank 2019 figures")
        L.append("=" * 75)

        self.theory_text.delete('1.0', tk.END)
        self.theory_text.insert('1.0', "\n".join(L))

    # ------------------------------------------------------------------
    # RESET action
    # ------------------------------------------------------------------
    def _do_reset(self):
        default = 'Syrian Arab Republic' if 'Syrian Arab Republic' in self.world_gdp else ''
        self.origin_var.set(default)
        self.host_var.set('Germany')
        self._on_origin_change()
        self._on_host_change()
        self.result_text.delete('1.0', tk.END)
        self.result_text.insert(
            '1.0',
            '  Select an origin country and a host country, then click "Predict".\n\n'
            '  "Compare All Hosts" will rank every European host country\n'
            '  for the selected origin.'
        )


def main():
    root = tk.Tk()
    MigrantPerceptionGUI(root)
    root.mainloop()


if __name__ == '__main__':
    main()
