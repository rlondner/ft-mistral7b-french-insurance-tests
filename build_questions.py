#!/usr/bin/env python3
"""Build test_questions.jsonl from training data + manual seeds."""
import json
import sys
from pathlib import Path

TRAINING_FILE = Path(__file__).parent / "mistral_lora_french_insurance_hcp_instruction.jsonl"
OUT_FILE = Path(__file__).parent / "test_questions.jsonl"

VERBATIM_STRIDE = 17  # 343 // 20

# 20 paraphrased entries. source_training_id -> (paraphrased_question, topic_tag).
# Reference answer is looked up from the training data at build time.
PARAPHRASED = [
    ("hcp-insurance-0002", "Quelle est la différence entre AMO et AMC pour un patient ?", "remboursement"),
    ("hcp-insurance-0003", "C'est quoi le tiers payant pour le patient ?", "remboursement"),
    ("hcp-insurance-0004", "Ticket modérateur ou dépassement, quelle distinction ?", "remboursement"),
    ("hcp-insurance-0005", "Un cardiologue secteur 2 me parle d'OPTAM, qu'est-ce que c'est ?", "acronyms"),
    ("hcp-insurance-0006", "Le DPTAM regroupe quoi exactement ?", "acronyms"),
    ("hcp-insurance-0007", "OPTAM et OPTAM-CO, quelle différence ?", "acronyms"),
    ("hcp-insurance-0008", "Qu'est-ce qui rend une complémentaire santé 'responsable' au sens de la loi ?", "remboursement"),
    ("hcp-insurance-0009", "Le dispositif 100 % Santé concerne quels équipements ?", "remboursement"),
    ("hcp-insurance-0010", "Comment se calcule le reste à charge du patient ?", "remboursement"),
    ("hcp-insurance-0011", "Un masseur-kiné doit-il avoir une RCP ?", "rc-pro"),
    ("hcp-insurance-0012", "RC Pro et RCP désignent-ils la même chose ?", "rc-pro"),
    ("hcp-insurance-0013", "Une assurance protection juridique, à quoi sert-elle dans un cabinet ?", "rc-pro"),
    ("hcp-insurance-0014", "Une multirisque professionnelle couvre quoi dans une officine ?", "rc-pro"),
    ("hcp-insurance-0015", "La garantie pertes d'exploitation indemnise quoi exactement ?", "rc-pro"),
    ("hcp-insurance-0016", "À quoi servent les indemnités journalières d'un contrat prévoyance ?", "prevoyance"),
    ("hcp-insurance-0017", "Comment fonctionne l'ITT pour un libéral ?", "prevoyance"),
    ("hcp-insurance-0019", "Qu'est-ce qu'une invalidité permanente partielle ?", "prevoyance"),
    ("hcp-insurance-0020", "Pouvez-vous distinguer ITT, IPT et IPP en quelques mots ?", "prevoyance"),
    ("hcp-insurance-0021", "Que recouvre la notion de PTIA dans un contrat ?", "prevoyance"),
    ("hcp-insurance-0022", "TNS, ça désigne qui en assurance ?", "acronyms"),
]

# 10 new in-domain questions with hand-authored reference answers.
NEW_QUESTIONS = [
    {
        "question": "Un médecin remplaçant en libéral doit-il souscrire sa propre RCP ?",
        "reference_answer": (
            "Oui, un médecin remplaçant exerce sous sa propre responsabilité civile professionnelle. "
            "Même si l'assurance du médecin remplacé peut intervenir ponctuellement, il est prudent et "
            "souvent exigé d'avoir une RCP personnelle. L'Ordre des médecins recommande systématiquement "
            "une couverture nominative."
        ),
        "topic_tag": "rc-pro",
    },
    {
        "question": "Quelle est la différence entre une mutuelle et une institution de prévoyance ?",
        "reference_answer": (
            "Une mutuelle est un organisme à but non lucratif régi par le Code de la mutualité, géré par "
            "ses adhérents. Une institution de prévoyance est régie par le Code de la sécurité sociale, "
            "paritaire, et intervient surtout sur les contrats collectifs d'entreprise. Les deux peuvent "
            "proposer santé et prévoyance, dans des cadres juridiques distincts."
        ),
        "topic_tag": "collectif",
    },
    {
        "question": "Un infirmier libéral peut-il pratiquer le tiers payant intégral pour ses patients ?",
        "reference_answer": (
            "L'infirmier conventionné applique le tiers payant pour la part Assurance Maladie obligatoire "
            "et peut compléter par le tiers payant sur la part complémentaire selon les conventions et les "
            "droits du patient (CSS, ALD, maternité, AT-MP notamment). Le tiers payant intégral suppose une "
            "compatibilité de flux et le respect des conditions de prise en charge."
        ),
        "topic_tag": "remboursement",
    },
    {
        "question": "Un médecin secteur 1 peut-il facturer un dépassement d'honoraires ?",
        "reference_answer": (
            "Un médecin de secteur 1 applique les tarifs conventionnés et ne pratique pas de dépassements, "
            "sauf en cas d'exigence particulière du patient (DE — Dépassement Exceptionnel), hors parcours "
            "de soins ou hors horaires conventionnels. Ces situations restent exceptionnelles et encadrées."
        ),
        "topic_tag": "remboursement",
    },
    {
        "question": "Quel est le délai de carence habituel sur les IJ d'un contrat prévoyance pour un médecin libéral ?",
        "reference_answer": (
            "Les délais de carence varient selon les contrats, généralement de 3 à 90 jours, parfois plus "
            "pour les maladies non hospitalisées. Pour un médecin libéral, il faut articuler ce délai avec "
            "les prestations de la CARMF et la franchise contractuelle. Le contrat précis doit être vérifié."
        ),
        "topic_tag": "prevoyance",
    },
    {
        "question": "Une mutuelle peut-elle refuser de rembourser une consultation chez un médecin non conventionné ?",
        "reference_answer": (
            "Une complémentaire santé peut limiter ou refuser le remboursement d'une consultation chez un "
            "médecin non conventionné (secteur 3), selon les garanties du contrat. Le contrat responsable "
            "encadre par ailleurs le remboursement des dépassements d'honoraires. Il faut consulter la "
            "grille de garanties pour les conditions exactes."
        ),
        "topic_tag": "remboursement",
    },
    {
        "question": "Que doit vérifier un kinésithérapeute libéral avant d'embaucher son premier salarié ?",
        "reference_answer": (
            "Le kinésithérapeute employeur doit adapter sa multirisque professionnelle pour inclure la RC "
            "employeur, vérifier la convention collective applicable, mettre en place la complémentaire "
            "santé collective obligatoire (ANI) et le régime de prévoyance conventionnel. La déclaration "
            "via la DSN et l'adhésion à la médecine du travail sont également requises."
        ),
        "topic_tag": "collectif",
    },
    {
        "question": "Une sage-femme libérale est-elle couverte pour les actes de télémédecine ?",
        "reference_answer": (
            "La sage-femme libérale doit vérifier que sa RCP couvre explicitement la téléconsultation et le "
            "télésoin. Les contrats récents intègrent généralement ces actes, mais une vérification écrite "
            "auprès de l'assureur est recommandée. La conformité aux référentiels HAS et à la déontologie "
            "reste indispensable."
        ),
        "topic_tag": "rc-pro",
    },
    {
        "question": "Quels sont les risques non assurables en RCP médicale ?",
        "reference_answer": (
            "Les actes intentionnels, les actes hors compétences ou hors qualifications, l'exercice illégal, "
            "et les amendes pénales sont généralement exclus. Certaines pratiques non reconnues ou "
            "expérimentales peuvent l'être aussi selon le contrat. Lire attentivement les exclusions et "
            "déclarer fidèlement son activité est indispensable."
        ),
        "topic_tag": "rc-pro",
    },
    {
        "question": "Comment un orthophoniste libéral peut-il protéger sa retraite en cas d'arrêt d'activité prolongé ?",
        "reference_answer": (
            "Au-delà du régime obligatoire (CARPIMKO), il peut souscrire un contrat de prévoyance avec rente "
            "en cas d'invalidité prolongée, un PER (Plan d'Épargne Retraite) et envisager un rachat de "
            "trimestres. La protection retraite se construit en combinant régime obligatoire, prévoyance et "
            "épargne longue."
        ),
        "topic_tag": "prevoyance",
    },
]


def infer_topic(question: str) -> str:
    q = question.lower()
    if any(t in q for t in ["rcp", "rc pro", "rcms", "responsabilité civile", "protection juridique", "multirisque"]):
        return "rc-pro"
    if any(t in q for t in ["prévoyance", " ij ", "ipt", "ipp", "itt", "ptia", "carmf", "madelin", "per"]):
        return "prevoyance"
    if any(t in q for t in ["ani", "ccn", "collectif", "dsn", "salarié", "pmss", "pass"]):
        return "collectif"
    if any(t in q for t in ["dmp", "rpps", "adeli", "finess", "cps", "sesam", "noemie", "fse", "dre"]):
        return "digital"
    if any(t in q for t in ["css", "cmu", "ald", "acs", "100 %", "tp ", "rac", "tm ", "dépassement"]):
        return "remboursement"
    return "acronyms"


def extract_qa(row):
    """Return (system, user, assistant) from a training row in the LLaMA-Factory
    instruction format: {instruction, input, output, system, metadata}.
    The `input` field is unused for this dataset (always empty)."""
    return row.get("system", ""), row["instruction"], row["output"]


def main():
    if not TRAINING_FILE.exists():
        print(f"ERROR: training file not found at {TRAINING_FILE}", file=sys.stderr)
        sys.exit(1)

    by_id = {}
    in_order = []
    with TRAINING_FILE.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            row_id = row["metadata"]["id"]
            by_id[row_id] = row
            in_order.append(row_id)

    entries = []
    seen_sources = set()

    # 20 verbatim by stride
    for i, idx in enumerate(range(0, len(in_order), VERBATIM_STRIDE)):
        if len(entries) >= 20:
            break
        row_id = in_order[idx]
        seen_sources.add(row_id)
        _, q, a = extract_qa(by_id[row_id])
        entries.append({
            "id": f"q{i + 1:03d}",
            "category": "verbatim",
            "topic_tag": infer_topic(q),
            "question": q,
            "reference_answer": a,
            "source_training_id": row_id,
        })

    # 20 paraphrased
    for j, (src_id, q, tag) in enumerate(PARAPHRASED):
        if src_id in seen_sources:
            print(f"WARNING: paraphrased source {src_id} overlaps verbatim sample", file=sys.stderr)
        if src_id not in by_id:
            print(f"ERROR: paraphrased source {src_id} not found in training", file=sys.stderr)
            sys.exit(1)
        _, _, a = extract_qa(by_id[src_id])
        entries.append({
            "id": f"q{20 + j + 1:03d}",
            "category": "paraphrased",
            "topic_tag": tag,
            "question": q,
            "reference_answer": a,
            "source_training_id": src_id,
        })

    # 10 new
    for k, nq in enumerate(NEW_QUESTIONS):
        entries.append({
            "id": f"q{40 + k + 1:03d}",
            "category": "new",
            "topic_tag": nq["topic_tag"],
            "question": nq["question"],
            "reference_answer": nq["reference_answer"],
            "source_training_id": None,
        })

    OUT_FILE.write_text(
        "\n".join(json.dumps(e, ensure_ascii=False) for e in entries) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(entries)} entries to {OUT_FILE}")


if __name__ == "__main__":
    main()
