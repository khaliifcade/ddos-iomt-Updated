const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType,
  Table, TableRow, TableCell, WidthType, ShadingType, BorderStyle,
  LevelFormat, PageBreak, Footer, PageNumber
} = require('docx');
const fs = require('fs');

const AC = "1F3864", SLOT = "FFF3CD", NOTE = "E8F0FE";

const h1 = t => new Paragraph({ heading: HeadingLevel.HEADING_1, spacing:{before:340,after:160},
  children:[new TextRun({text:t,bold:true,size:30,color:AC})]});
const h2 = t => new Paragraph({ heading: HeadingLevel.HEADING_2, spacing:{before:240,after:110},
  children:[new TextRun({text:t,bold:true,size:25,color:AC})]});
const h3 = t => new Paragraph({ heading: HeadingLevel.HEADING_3, spacing:{before:190,after:90},
  children:[new TextRun({text:t,bold:true,size:22,italics:true})]});
const p = (t,o={}) => new Paragraph({ spacing:{after:o.after??140,line:300},
  alignment:o.align, children:[new TextRun({text:t,size:22,bold:o.bold,italics:o.italics})]});
const rp = (parts,o={}) => new Paragraph({ spacing:{after:o.after??140,line:300},
  children:parts.map(x=>new TextRun({text:x.t,bold:x.b,italics:x.i,size:22,font:x.m?"Consolas":undefined}))});
const bul = (t,l=0) => new Paragraph({ numbering:{reference:"b",level:l}, spacing:{after:70},
  children:[new TextRun({text:t,size:22})]});
const bulR = (parts,l=0) => new Paragraph({ numbering:{reference:"b",level:l}, spacing:{after:70},
  children:parts.map(x=>new TextRun({text:x.t,bold:x.b,italics:x.i,size:22,font:x.m?"Consolas":undefined}))});

function slot(caption, source, cols, cmd){
  const kids = [
    new Paragraph({ spacing:{before:150,after:60},
      children:[new TextRun({text:caption,bold:true,size:21})]}),
    new Paragraph({ spacing:{after:40},
      children:[new TextRun({text:"[ FILL FROM ] "+source,size:20,font:"Consolas",color:"9C6500"})]}),
  ];
  if(cols) kids.push(new Paragraph({ spacing:{after:40},
    children:[new TextRun({text:"columns: "+cols,size:19,font:"Consolas",color:"666666"})]}));
  if(cmd) kids.push(new Paragraph({ spacing:{after:0},
    children:[new TextRun({text:"reproduce: "+cmd,size:19,font:"Consolas",color:"666666"})]}));
  return new Table({
    columnWidths:[9300], width:{size:9300,type:WidthType.DXA},
    rows:[new TableRow({children:[new TableCell({
      width:{size:9300,type:WidthType.DXA},
      shading:{type:ShadingType.CLEAR,fill:SLOT},
      margins:{top:110,bottom:110,left:150,right:150},
      children:kids })]})]
  });
}

function note(parts){
  return new Paragraph({ spacing:{before:130,after:150}, indent:{left:190,right:190},
    shading:{type:ShadingType.CLEAR,fill:NOTE},
    border:{left:{style:BorderStyle.SINGLE,size:18,color:"1A73E8",space:8}},
    children:parts.map(x=>new TextRun({text:x.t,bold:x.b,italics:x.i,size:21}))});
}

function tbl(headers, rows, widths){
  const total = widths.reduce((a,b)=>a+b,0);
  return new Table({ columnWidths:widths, width:{size:total,type:WidthType.DXA},
    rows:[
      new TableRow({tableHeader:true,children:headers.map((h,i)=>new TableCell({
        width:{size:widths[i],type:WidthType.DXA},
        shading:{type:ShadingType.CLEAR,fill:AC},
        margins:{top:75,bottom:75,left:105,right:105},
        children:[new Paragraph({children:[new TextRun({text:h,bold:true,color:"FFFFFF",size:20})]})]}))}),
      ...rows.map((r,ri)=>new TableRow({children:r.map((c,i)=>new TableCell({
        width:{size:widths[i],type:WidthType.DXA},
        shading: ri%2 ? {type:ShadingType.CLEAR,fill:"F3F6FB"} : undefined,
        margins:{top:65,bottom:65,left:105,right:105},
        children:[new Paragraph({children:[new TextRun({text:String(c),size:20})]})]}))}))
    ]});
}
const gap = () => new Paragraph({spacing:{after:170},children:[new TextRun("")]});
const fig = (n,t) => new Paragraph({spacing:{before:150,after:160}, indent:{left:190},
  children:[new TextRun({text:`Figure ${n}. `,bold:true,size:21}),new TextRun({text:t,size:21}),
            new TextRun({text:`   [figures/fig${String(n).padStart(2,"0")}_*.png]`,size:19,font:"Consolas",color:"9C6500"})]});

const C = [];

// ===================== TITLE =====================
C.push(new Paragraph({spacing:{after:100},children:[new TextRun({
  text:"BICTP-IoMT: A Blockchain-Based Intelligent Continuous Threat Prediction Framework for the Internet of Medical Things",
  bold:true,size:34,color:AC})]}));
C.push(p("Taghreed Alkhodaidi, [co-authors]",{after:60}));
C.push(p("Faculty of Computing and Information Technology, King Abdulaziz University, Jeddah, Saudi Arabia",{italics:true,after:220}));

C.push(note([{t:"HOW TO USE THIS DOCUMENT. ",b:true},{t:"Every narrative section is written and ready. Yellow blocks are result slots: run the named script, open the named CSV, and paste the numbers in. Do not write a number that no script produced — that is the one habit that makes a paper unreviewable. Blue blocks are decisions you must make once the numbers arrive."}]));

// ===================== ABSTRACT =====================
C.push(h1("Abstract"));
C.push(p("The Internet of Medical Things (IoMT) has made continuous patient monitoring routine, and in doing so has widened the attack surface of clinical networks to a degree that conventional perimeter defence does not address. Denial-of-service attacks are especially consequential here because they compromise availability, and in a monitoring context availability is a patient-safety property rather than a service-level one. Machine-learning intrusion detection has been applied widely to this setting, but three gaps persist: detectors are validated on corpora whose recording conditions are never audited, they are trained once and deployed against traffic whose composition drifts, and where they are federated across institutions the aggregation step is itself an unprotected attack surface."));
C.push(rp([{t:"This paper presents BICTP-IoMT, a seven-stage framework that addresses these three gaps as a single pipeline. "},{t:"Stage 1",b:true},{t:" is a provenance audit gate that screens every candidate feature for capture-session dependence before any model is fitted, using a partition-transfer criterion and a dominance criterion. "},{t:"Stages 2–4",b:true},{t:" are a residual feature extractor feeding a dual-head cascade with energy-based open-set rejection, which separates attack detection from attack-cardinality attribution so that failure can be localised to a head rather than absorbed into an aggregate. "},{t:"Stage 5",b:true},{t:" is a recurrent prediction head that estimates the threat state ahead of arrival. "},{t:"Stage 6",b:true},{t:" is drift-triggered incremental adaptation constrained by rehearsal and elastic weight consolidation. "},{t:"Stage 7",b:true},{t:" is a ledger-attested federated aggregation layer in which each client's validation score is cryptographically bound to the parameters that produced it."}]));
C.push(slot("Abstract — headline results","results/02_ablation.csv, 03_baselines_detect.csv, 06_drift.csv, 07_federated_summary.csv, 08_wustl_modality.csv",
  "gate effect; detection F1; drift error reduction; poison rate at which each defense fails; WUSTL fusion gain",
  "python src/run_all.py"));
C.push(gap());
C.push(p("Keywords: IoMT; intrusion detection; federated learning; blockchain; concept drift; dataset provenance; continuous threat prediction",{italics:true}));

C.push(new Paragraph({children:[new PageBreak()]}));

// ===================== 1 INTRO =====================
C.push(h1("1.  Introduction"));
C.push(p("Connected medical devices — infusion pumps, patient monitors, implantable cardiac devices, wearable telemetry — now form a dense and heterogeneous network layer inside hospitals. The clinical value is direct: continuous vitals, remote titration, earlier deterioration alerts. The security consequence is equally direct. Each device is a network endpoint, most run firmware that cannot be patched on a normal enterprise cycle, and many speak lightweight protocols such as MQTT that were not designed with adversarial traffic in mind."));
C.push(p("Availability attacks deserve particular attention in this setting. In an enterprise network a denial-of-service event is an outage. On a monitoring gateway it is a period during which deterioration goes unobserved. This asymmetry motivates detectors that are not merely accurate in aggregate but dependable under the operating conditions a hospital network actually presents: shifting traffic composition, previously unseen attack variants, and — where detection is pooled across institutions — the possibility that a participating site is itself compromised."));
C.push(h2("1.1  Three gaps in current practice"));
C.push(rp([{t:"Evidentiary. ",b:true},{t:"Published IoMT detectors routinely report accuracies above 99%. Such figures are only interpretable if the evaluation controls for the way the corpus was recorded. Public intrusion-detection datasets are assembled by capturing each attack class in a separate session, so any feature correlated with recording conditions can act as a class label. Random train/test splits cannot detect this, because both partitions inherit the same session structure."}]));
C.push(rp([{t:"Temporal. ",b:true},{t:"Detectors are typically fitted once and evaluated on a fixed test partition. Deployed traffic composition changes as devices are added, firmware is updated, and adversaries adapt. A model that is never revised degrades, and the degradation is silent."}]));
C.push(rp([{t:"Trust. ",b:true},{t:"Federated learning is attractive in healthcare because raw traffic need not leave the institution. But parameter averaging assumes honest participants. A single compromised site can steer the global model, and the aggregation decision leaves no record that a third party could later audit."}]));
C.push(h2("1.2  Contributions"));
C.push(bulR([{t:"A seven-stage framework, BICTP-IoMT",b:true},{t:", that treats provenance auditing, hierarchical detection, forward prediction, drift adaptation, and attested aggregation as one pipeline rather than as separate concerns."}]));
C.push(bulR([{t:"A provenance audit gate",b:true},{t:" with two operational criteria (partition-transfer score and dominance ratio) that excludes capture-dependent features before fitting, together with the ablation evidence that motivates it."}]));
C.push(bulR([{t:"An honestly baselined prediction head",b:true},{t:", compared against persistence, windowed-majority, and order-1 Markov predictors at four horizons — comparisons that are absent from the IoMT prediction literature."}]));
C.push(bulR([{t:"A ledger-attested aggregation layer",b:true},{t:" evaluated against Krum, coordinate-wise median, and trimmed mean under identical poisoning, with the latency and storage cost of attestation reported rather than assumed negligible."}]));
C.push(bulR([{t:"Cross-corpus evaluation",b:true},{t:" on CIC IoMT 2024 (WiFi–MQTT) and WUSTL EHMS 2020, with leakage audits on the biometric modality."}]));
C.push(p("Section 2 reviews related work. Section 3 states the threat model. Section 4 specifies the framework. Section 5 describes the experimental protocol. Section 6 reports results stage by stage. Sections 7 and 8 discuss implications and threats to validity."));

// ===================== 2 RELATED =====================
C.push(h1("2.  Related Work"));
C.push(h2("2.1  Machine-learning intrusion detection for IoMT"));
C.push(slot("Related work — IoMT IDS","your existing reference list","Group by: (a) classical ML on CICIoMT2024, (b) deep architectures, (c) federated IoMT, (d) interpretable IDS. For each, state the reported figure AND whether provenance was controlled.",null));
C.push(gap());
C.push(p("Two observations organise this literature. First, tree ensembles remain competitive with deep architectures on flow-summary features, which suggests the representation rather than the model class is the binding constraint. Second, reported figures cluster tightly near saturation, which is precisely the regime in which leakage is both most likely and least examined."));
C.push(h2("2.2  Dataset artefacts and evaluation protocol"));
C.push(p("A parallel literature documents design artefacts in network intrusion-detection corpora — timing regularities that encode capture sessions, address fields that encode class, and split protocols that permit near-duplicate records to appear on both sides. Work on CICIDS2017 and its successors has catalogued these systematically, and broader analyses of machine learning in security identify spurious correlation and sampling bias as recurring failure modes. Domain-specific critiques of CICIoMT2024 have proposed uniform windowing and structured splitting as partial remedies."));
C.push(rp([{t:"BICTP-IoMT's Stage 1 operationalises this line of work as a runtime component rather than as a post-hoc critique. "},{t:"The framework's contribution here is not the observation that artefacts exist — that is established — but a concrete, threshold-based screening procedure executed before fitting, whose decisions are recorded and auditable.",b:true}]));
C.push(h2("2.3  Byzantine-robust and attested aggregation"));
C.push(p("Krum, coordinate-wise median, and trimmed mean provide Byzantine robustness under a minority of malicious clients. Blockchain-based federated learning has been proposed for healthcare, generally motivated by auditability rather than by robustness gains over these rules. Section 6.7 evaluates BICTP-IoMT's attestation layer against all three, because a blockchain component that does not outperform trimmed mean should be justified as a provenance mechanism and not as a defence."));

C.push(new Paragraph({children:[new PageBreak()]}));

// ===================== 3 THREAT MODEL =====================
C.push(h1("3.  Threat Model and Problem Formulation"));
C.push(h2("3.1  Deployment setting"));
C.push(p("BICTP-IoMT is intended for a gateway or segment monitor observing traffic to and from IoMT devices within a clinical network, with optional federation across institutions. Flows are summarised into fixed-length feature vectors; the detector consumes these in arrival order and emits, per flow, a detection decision, an attack-family attribution, a novelty score, and a forward threat-state estimate."));
C.push(h2("3.2  Adversary capabilities"));
C.push(tbl(["Adversary","Capability","Framework stage engaged"],[
  ["Network attacker","Injects flooding, reconnaissance, or protocol-abuse traffic","S2–S4 detection and attribution"],
  ["Adaptive attacker","Varies attack composition over time","S6 drift adaptation"],
  ["Novel-variant attacker","Uses an attack family absent from training","S4 open-set rejection"],
  ["Malicious federation participant","Submits poisoned updates, up to a majority","S7 attested aggregation"],
  ["Corpus artefact (non-adversarial)","Recording conditions correlated with class","S1 provenance gate"],
],[2200,4000,3100]));
C.push(gap());
C.push(h2("3.3  Why attack cardinality is hard in principle"));
C.push(rp([{t:"Distributedness — whether a flood originates from one source or many — is a property of a "},{t:"set of concurrent flows",i:true},{t:", not of any single flow. A per-flow summary schema that contains no source identifier and no source-count field carries no field whose value is determined by that property. Windowed aggregate statistics may retain partial traces, so we do not claim the distinction is unrecoverable in principle; we claim, and test in Section 6.2, that it is not recoverable from this schema once capture provenance is controlled, and that increasing model depth does not change that outcome."}]));
C.push(note([{t:"Wording discipline. ",b:true},{t:"Do not write \"cannot in principle be expressed.\" CICIoMT2024 features are computed over windows, not single packets, so a reviewer can construct a counterexample and the whole audit loses credibility. The sentence above is the defensible version — keep it."}]));

// ===================== 4 FRAMEWORK =====================
C.push(h1("4.  The BICTP-IoMT Framework"));
C.push(fig(1,"BICTP-IoMT architecture. Seven stages from raw flow records to attested global model."));
C.push(h2("4.1  Stage 1 — Provenance audit gate"));
C.push(p("Before fitting, each candidate feature is subjected to two tests on the attack-cardinality sub-task, which is the task most vulnerable to session artefacts."));
C.push(rp([{t:"Partition Transfer Score. ",b:true},{t:"For feature f, let M_in be its single-feature MCC under a random split and M_cross its mean MCC under protocol-disjoint transfer. PTS(f) = M_cross / M_in. A mechanism-related feature loses power across protocol families; a session-encoding feature does not."}]));
C.push(rp([{t:"Dominance ratio. ",b:true},{t:"D = M_cross(f_1) / M_cross(f_2) for the top two features. On a task no single scalar should solve, D above threshold is a leakage signature."}]));
C.push(rp([{t:"A feature is gated out when M_cross(f) \u2265 \u03c4_mcc and D \u2265 \u03c4_dom. Thresholds are configuration parameters (\u03c4_mcc = 0.90, \u03c4_dom = 3.0 in our runs); the gate's decisions and the values that produced them are written to disk and reported in full."}]));
C.push(slot("Table 1. Stage-1 gate decision and single-feature ranking.","results/02_gate_decision.json + results/02_gate_singlefeature_cardinality.csv",
  "feature | in_mcc | cross_mcc | cross_std | n_partitions | pts   — report top 10 rows",
  "python src/02_provenance_gate.py"));
C.push(gap());
C.push(h2("4.2  Stages 2–4 — Residual extractor, dual-head cascade, open-set rejection"));
C.push(p("Gated features are standardised and passed to a residual multi-layer extractor producing a shared latent code. The L1 head performs benign-versus-attack detection from the deepest representation. The L2 head performs family attribution and cardinality, and additionally reads a wider intermediate layer where packet-size and timing moments remain recoverable. Open-set rejection uses a free-energy score thresholded at a training-set percentile."));
C.push(rp([{t:"The cascade's justification is diagnostic, not accuracy. ",b:true},{t:"Separating the heads localises where failure occurs and permits each to be thresholded, adapted, and retrained independently — which matters in Section 6.6, where L1 remains stable under drift and L2 does not. Section 6.3 reports whether the cascade also improves aggregate accuracy over a flat gated classifier; it is reported as measured."}]));
C.push(h2("4.3  Stage 5 — Continuous threat prediction"));
C.push(p("A GRU over a sliding window of latent codes estimates the threat state k flows ahead. Because flow labels are strongly autocorrelated, the head is evaluated against persistence, windowed-majority, and order-1 Markov predictors at k \u2208 {1,3,5,10}."));
C.push(note([{t:"Methods caveat that must be stated: ",b:true},{t:"CIC IoMT 2024 provides no timestamp, flow identifier, or sequence number. The sequence used is within-capture row order, a surrogate for temporal order. Say this in Section 5, not in a footnote."}]));
C.push(h2("4.4  Stage 6 — Drift-triggered incremental adaptation"));
C.push(p("ADWIN monitors L1 error. On a detected change, incremental fine-tuning runs over the recent buffer, constrained by a rehearsal reservoir and elastic weight consolidation to limit forgetting. Two shift surrogates are evaluated (Section 6.6): capture-sequential and a Dirichlet composition schedule independent of capture order."));
C.push(h2("4.5  Stage 7 — Ledger-attested federated aggregation"));
C.push(p("Each client fits locally and submits parameters. The aggregator scores each submission on a held-out clean validation set and computes reputation weights by softmax. Each (parameter digest, score) pair is appended to a hash chain, so the weighting that produced any global model can be re-verified by anyone holding the parameters."));
C.push(note([{t:"Trust assumption — state it explicitly. ",b:true},{t:"Reputation scores come from a clean validation set held at the aggregator. That is an external trust anchor, and it is what permits operation past a 50% malicious majority. Robust aggregation without such an anchor cannot exceed 50% — an impossibility result, not an engineering gap. Concede that the anchor also enables simpler defences, then show in Section 6.7 what attestation adds beyond them."}]));

C.push(new Paragraph({children:[new PageBreak()]}));

// ===================== 5 SETUP =====================
C.push(h1("5.  Experimental Setup"));
C.push(h2("5.1  Corpora"));
C.push(slot("Table 2. Corpus characteristics after preprocessing.","results/01_data_profile.json",
  "rows, columns, duplicates removed, per-class counts (19 fine / 6 family / binary), imbalance ratio; WUSTL: rows, dropped leakage columns, class counts",
  "python src/01_data_prep.py"));
C.push(gap());
C.push(rp([{t:"CIC IoMT 2024 (WiFi–MQTT)",b:true},{t:" supplies 18 attack classes plus benign traffic captured against 40 medical devices. Labels are derived from filenames; duplicates are removed before splitting. "},{t:"WUSTL EHMS 2020",b:true},{t:" supplies 16,318 records pairing 35 flow features with eight patient vitals. Its attacks are spoofing and data alteration only — it contains no denial-of-service traffic, which we verify rather than assume. SrcAddr, DstAddr, SrcMac, DstMac, Sport and Dport are dropped: with one source host, one destination host and two MAC addresses, these columns are label proxies."}]));
C.push(h2("5.2  Evaluation protocol"));
C.push(bul("Protocol-disjoint transfer for all cardinality results: train on three protocol families, test on the held-out fourth."));
C.push(bul("Random stratified splits reported alongside, so the gap between protocols is visible."));
C.push(bul("Every table reports the majority-class baseline, so a reader can see what a trivial predictor scores."));
C.push(bul("All runs repeated with n = 5 seeds; tables report mean and a normal-approximation 95% interval, stated as indicative at this n."));
C.push(bul("Averaging (macro / micro / binary) is named in every table caption."));
C.push(h2("5.3  Implementation and compute"));
C.push(slot("Table 3. Compute environment.","fill from src/00_verify_env.py output",
  "CPU model and cores | RAM | GPU model and VRAM | Python | torch | wall-clock per stage",
  "python src/00_verify_env.py"));

// ===================== 6 RESULTS =====================
C.push(h1("6.  Results"));
C.push(h2("6.1  Stage 1 — What the provenance gate removes"));
C.push(fig(2,"Single-feature MCC under protocol-disjoint transfer, cardinality sub-task, top 15 features."));
C.push(slot("Table 4. IAT ablation on the cardinality sub-task.","results/02_ablation.csv",
  "config (retained | gated) | protocol (random_split, ICMP, SYN, TCP, UDP) | n_test | f1 | mcc | benign_fpr",
  "python src/02_provenance_gate.py"));
C.push(gap());
C.push(p("Report the drop under both protocols, and state the majority-class MCC alongside so the residual is interpretable. If the gated MCC sits near zero, say so plainly — understating it invites a reviewer to compute it and conclude you were hiding it."));
C.push(fig(3,"Control: the same probe on benign-versus-attack, where the gated feature's power transfers cleanly. The artefact is specific to the cardinality sub-task, which is why the gate is applied there."));

C.push(h2("6.2  Depth does not substitute for schema"));
C.push(slot("Table 5. Cardinality under protocol-disjoint transfer: tree ensemble versus deep extractor, gated features.","results/03_baselines_cardinality.csv + results/04_bictp_cardinality.csv",
  "model | config | held_out | n_test | f1 | mcc | balanced_accuracy",
  "python src/03_baselines.py --task cardinality; python src/04_bictp_train.py"));
C.push(gap());
C.push(p("Representational capacity is the standard explanation offered when a model underperforms. Demonstrating the same collapse with a deep extractor removes that explanation and locates the constraint in the feature schema. This is a design finding, not a defect of the framework: it is the empirical justification for Stage 1 operating before Stage 2 rather than after it."));

C.push(h2("6.3  Stages 2–4 — Detection, attribution, and open-set rejection"));
C.push(slot("Table 6. Benign-versus-attack detection, gated features, held-out test partition.","results/03_baselines_detect.csv + results/04_bictp_detect.csv",
  "model | params | train_s | accuracy | precision | recall | f1 | mcc | benign_fpr | pr_auc  (+ majority_class row)",
  "python src/03_baselines.py --task detect"));
C.push(gap());
C.push(slot("Table 7. Cascade versus flat gated classifier, three-class benign/DoS/DDoS.","results/04_bictp_cascade.csv",
  "configuration | macro_f1 | mcc | balanced_accuracy | benign_fpr | per-head f1 (L1, L2)",
  "python src/04_bictp_train.py --cascade-ablation"));
C.push(gap());
C.push(p("Report the per-head figures. If the cascade matches rather than exceeds the flat classifier, state that and rest the justification on failure localisation and independent adaptability, both of which are demonstrated in Section 6.6. Also report the benign false-positive cost of gating: removing an artefact makes benign separation harder as well as making cardinality honest, and presenting the gate as free would be inaccurate."));
C.push(slot("Table 8. Open-set rejection, unseen-family holdout.","results/04_bictp_openset.csv",
  "held_out_family | AUROC | TPR@95 | rejection_rate | accuracy_on_known",
  "python src/04_bictp_train.py --openset"));

C.push(h2("6.4  Stage 5 — Prediction against trivial baselines"));
C.push(fig(4,"Label agreement as a function of lag. The high agreement at short lags is why persistence is a demanding baseline and why prediction results must be reported against it."));
C.push(slot("Table 9. Forward threat-state prediction, four horizons.","results/05_temporal.csv + results/05_label_acf.csv",
  "horizon | method (persistence, majority_window, markov1, bictp_gru) | f1 | mcc | accuracy",
  "python src/05_temporal.py"));
C.push(gap());
C.push(note([{t:"Decision point. ",b:true},{t:"If the GRU does not beat persistence at most horizons, the prediction claim must be reduced to a feasibility demonstration and removed from the abstract. The script prints this verdict directly. Reporting a prediction head that loses to y(t+k) = y(t) is a rejection; reporting the comparison honestly and scoping the claim is not."}]));

C.push(h2("6.5  Stage 6 — Drift adaptation under two surrogates"));
C.push(slot("Table 10. Adaptation versus frozen model.","results/06_drift.csv",
  "surrogate (capture | dirichlet) | model (frozen, incremental, +rehearsal, +EWC) | pre_shift_f1 | post_shift_f1 | recovery_rounds | error_reduction_pct",
  "python src/06_drift.py --surrogate capture; --surrogate dirichlet"));
C.push(gap());
C.push(p("Two surrogates are reported because a single capture-sequential surrogate would be in tension with Stage 1's own argument that capture order carries provenance information. The tension is resolved rather than hedged: capture order is unacceptable when evaluating detection accuracy, because there class identity is confounded with session; it is acceptable when evaluating adaptation, because what is measured is recovery from a compositional change, not class separation. The Dirichlet surrogate, which is independent of capture order, is reported alongside to show the conclusion does not depend on that argument."));
C.push(fig(5,"Detection F1 over the stream for frozen and adaptive configurations, with ADWIN detections marked."));

C.push(h2("6.6  Stage 7 — Attested aggregation under poisoning"));
C.push(slot("Table 11. Final-round macro-F1 by defense and poison rate.","results/07_federated_summary.csv",
  "poison_rate | fedavg | krum | median | trimmed_mean | bictp_ledger",
  "python src/07_federated.py"));
C.push(gap());
C.push(slot("Table 12. Attestation overhead.","results/07_ledger_overhead.csv",
  "entries | ms_per_entry | kb_per_round | wall_seconds | chain_verifies",
  "python src/07_federated.py"));
C.push(gap());
C.push(note([{t:"Decision point. ",b:true},{t:"Compare bictp_ledger against trimmed_mean and Krum at every rate. If it wins, the robustness claim stands and the overhead table shows its price. If it merely matches them, reframe: the contribution is that the aggregation decision becomes independently verifiable after the fact, which no robust-averaging rule provides. Both outcomes are publishable. Claiming robustness the table does not show is not."}]));
C.push(fig(6,"Macro-F1 against poison rate for all five aggregators. The 50% line is marked, and the trust-anchor assumption that permits operation beyond it is stated in the caption."));

C.push(h2("6.7  Cross-corpus evaluation on WUSTL EHMS 2020"));
C.push(slot("Table 13. Modality ablation and leakage audits.","results/08_wustl_modality.csv + results/08_wustl_leakage.csv",
  "modality (majority, network_only, biometric_only, fused) | n_features | f1 | f1_std | mcc; audits B (permuted biometrics), C (subject probe), D (group-disjoint)",
  "python src/08_wustl.py"));
C.push(gap());
C.push(p("The fusion result is reported together with the three audits that test it. WUSTL EHMS is a single testbed with one host pair, so a biometric gain could reflect subject or session identity rather than attack behaviour. If the permutation control preserves the gain, that is reported as a leakage finding — which is itself evidence for the necessity of Stage 1, applied to a corpus other than the one that motivated it."));

C.push(new Paragraph({children:[new PageBreak()]}));

// ===================== 7 DISCUSSION =====================
C.push(h1("7.  Discussion"));
C.push(h2("7.1  What the framework delivers"));
C.push(slot("Stage-by-stage summary.","all results/*.csv",
  "One row per stage: claim | supporting table | measured effect | verdict (supported / partially / not supported)",null));
C.push(gap());
C.push(h2("7.2  Where it does not help"));
C.push(p("A framework evaluated only where it wins is not evaluated. Report here, in plain terms: any stage whose ablation shows no gain; the benign false-positive cost of gating; and the fact that depth does not recover attack cardinality. These are not concessions extracted by a reviewer — stating them first is what makes the positive results credible."));
C.push(h2("7.3  Deployment considerations"));
C.push(p("Inference cost per flow, memory footprint of the rehearsal reservoir, ledger storage growth per federation round, and the gateway class on which the model is deployable follow from Tables 3, 10 and 12. State them as measured numbers, and state the trust anchor Stage 7 requires as an operational prerequisite rather than an implementation detail."));

C.push(h1("8.  Threats to Validity"));
C.push(bulR([{t:"Temporal surrogate. ",b:true},{t:"CIC IoMT 2024 carries no timestamp or flow identifier; within-capture row order stands in for time. Prediction and drift results should be read as evidence of feasibility under a surrogate ordering."}]));
C.push(bulR([{t:"Ledger simulation. ",b:true},{t:"Stage 7's chain is an in-process hash chain, not a deployed distributed ledger. It measures attestation cost and provides the verifiability property; it does not model consensus latency or fork behaviour."}]));
C.push(bulR([{t:"Single-testbed corpora. ",b:true},{t:"Both datasets originate from single laboratory testbeds with one attacking node. Learned decision rules may encode properties of that tooling. Stage 1 mitigates the most visible instance; it does not eliminate the class of problem."}]));
C.push(bulR([{t:"Gate thresholds. ",b:true},{t:"\u03c4_mcc and \u03c4_dom are configuration choices, not derived quantities. A sensitivity sweep over both is reported so the gate's decisions can be assessed independently of the values we selected."}]));
C.push(bulR([{t:"Federation partitioning. ",b:true},{t:"Client shards are simulated by random partition, which does not model how traffic is genuinely distributed across hospital gateways."}]));

C.push(h1("9.  Conclusion"));
C.push(slot("Conclusion — write last.","all results",
  "Structure: (1) what the framework is; (2) what each stage measurably delivers; (3) what it does not; (4) the deployment implication; (5) one sentence on the evaluation-protocol lesson. Do not introduce any number that has not appeared in Section 6.",null));

C.push(h1("References"));
C.push(p("[Carry over your existing numbered list. New entries required by this manuscript: the CICIoMT2024 source paper (Dadkhah et al.); the WUSTL EHMS paper (Hady et al., IEEE Access 2020); Krum (Blanchard et al.); coordinate-wise median and trimmed mean (Yin et al.); ADWIN (Bifet & Gavald\u00e0); elastic weight consolidation (Kirkpatrick et al.); energy-based open-set detection (Liu et al.); and the dataset-artefact literature cited in Section 2.2.]",{italics:true}));

// ===================== APPENDIX =====================
C.push(new Paragraph({children:[new PageBreak()]}));
C.push(h1("Appendix A.  Script-to-Section Map"));
C.push(tbl(["Script","Produces","Feeds"],[
  ["00_verify_env.py","console report","Table 3"],
  ["01_data_prep.py","01_data_profile.json","Table 2, Section 5.1"],
  ["02_provenance_gate.py","02_gate_decision.json, 02_gate_singlefeature_*.csv, 02_ablation.csv","Tables 1, 4; Figures 2, 3"],
  ["03_baselines.py","03_baselines_detect.csv, 03_baselines_cardinality.csv","Tables 5, 6"],
  ["04_bictp_train.py","04_bictp_*.csv","Tables 5, 6, 7, 8"],
  ["05_temporal.py","05_temporal.csv, 05_label_acf.csv","Table 9; Figure 4"],
  ["06_drift.py","06_drift.csv","Table 10; Figure 5"],
  ["07_federated.py","07_federated_summary.csv, 07_ledger_overhead.csv","Tables 11, 12; Figure 6"],
  ["08_wustl.py","08_wustl_modality.csv, 08_wustl_leakage.csv","Table 13"],
  ["09_figures.py","figures/fig01–fig10.png","all figures"],
],[2500,4000,2800]));
C.push(gap());
C.push(note([{t:"Reproducibility. ",b:true},{t:"Release the repository, the gated feature list, and the protocol-disjoint split indices under a DOI. For a paper whose Stage 1 is an evidentiary-integrity mechanism, artifact availability is not optional — a reviewer will read its absence as inconsistency."}]));

// ===================== BUILD =====================
const doc = new Document({
  creator:"BICTP-IoMT", title:"BICTP-IoMT Manuscript",
  numbering:{config:[{reference:"b",levels:[
    {level:0,format:LevelFormat.BULLET,text:"\u2022",alignment:AlignmentType.LEFT,
      style:{paragraph:{indent:{left:450,hanging:230}}}},
    {level:1,format:LevelFormat.BULLET,text:"\u25E6",alignment:AlignmentType.LEFT,
      style:{paragraph:{indent:{left:900,hanging:230}}}}]}]},
  styles:{default:{document:{run:{font:"Calibri",size:22}}}},
  sections:[{
    properties:{page:{size:{width:12240,height:15840},margin:{top:1100,bottom:1100,left:1300,right:1300}}},
    footers:{default:new Footer({children:[new Paragraph({alignment:AlignmentType.CENTER,
      children:[new TextRun({text:"BICTP-IoMT manuscript skeleton   |   ",size:17,color:"888888"}),
                new TextRun({children:[PageNumber.CURRENT],size:17,color:"888888"})]})]})},
    children:C
  }]
});

Packer.toBuffer(doc).then(b=>{
  fs.writeFileSync('/mnt/user-data/outputs/BICTP-IoMT_Manuscript.docx', b);
  console.log('manuscript written');
});
