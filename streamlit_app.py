import json
import re
import string
from typing import Any, Dict, Iterator, List, Optional, Tuple

import streamlit as st
import streamlit.components.v1 as components

from seqs import DNASequence, LigandSequence, ProteinSequence, RNASequence
from utils import CcdConverter, JSONGenerator

AF3_INPUT_DOCS_URL = "https://github.com/google-deepmind/alphafold3/blob/main/docs/input.md"

MSA_SOURCE_OPTIONS = [
    "Unset (AF3 default)",
    'Explicit empty string ("")',
    "Inline A3M",
    "Path",
]


def inject_app_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
            --af3-ink: #101828;
            --af3-muted: #475467;
            --af3-accent: #0f766e;
            --af3-accent-2: #155eef;
            --af3-panel: rgba(255,255,255,0.92);
            --af3-border: rgba(16,24,40,0.08);
        }
        .af3-hero {
            border: 1px solid var(--af3-border);
            background:
                radial-gradient(circle at 0% 0%, rgba(15,118,110,0.15), transparent 50%),
                radial-gradient(circle at 100% 0%, rgba(21,94,239,0.12), transparent 45%),
                linear-gradient(180deg, #ffffff 0%, #f8fafc 100%);
            border-radius: 16px;
            padding: 1rem 1.1rem;
            margin-bottom: 0.75rem;
        }
        .af3-hero h2 {
            margin: 0;
            font-size: 1.15rem;
            color: var(--af3-ink);
        }
        .af3-hero p {
            margin: 0.35rem 0 0 0;
            color: var(--af3-muted);
            line-height: 1.35;
        }
        .af3-chip-row {
            display: flex;
            gap: 0.4rem;
            flex-wrap: wrap;
            margin-top: 0.55rem;
        }
        .af3-chip {
            display: inline-block;
            border: 1px solid rgba(15,118,110,0.18);
            background: rgba(15,118,110,0.06);
            color: #0f5f59;
            border-radius: 999px;
            padding: 0.16rem 0.55rem;
            font-size: 0.78rem;
            font-weight: 600;
        }
        div[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
            line-height: 1.3;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def reset_parse_error_flag() -> None:
    st.session_state["_af3_parse_error"] = False


def mark_parse_error(message: str) -> None:
    st.session_state["_af3_parse_error"] = True
    st.error(message)


def parse_json_array_input(raw_value: str, field_name: str) -> Optional[List[Any]]:
    raw_value = (raw_value or "").strip()
    if not raw_value:
        return None

    try:
        parsed = json.loads(raw_value)
    except json.JSONDecodeError:
        mark_parse_error(f"{field_name} must be valid JSON.")
        return None

    if not isinstance(parsed, list):
        mark_parse_error(f"{field_name} must be a JSON array (for example: [] or [{{...}}]).")
        return None

    return parsed


def parse_optional_json_array_with_mode(mode: str, raw_value: str, field_name: str) -> Optional[List[Any]]:
    if mode == "Unset (omit field)":
        return None
    if mode == "Explicit empty list []":
        return []
    if not (raw_value or "").strip():
        return None
    parsed = parse_json_array_input(raw_value, field_name)
    return parsed


def normalize_optional_text(raw_value: str) -> Optional[str]:
    text = (raw_value or "").strip()
    return text or None


def parse_ccd_codes(raw_value: str, field_name: str) -> Optional[List[str]]:
    raw_value = (raw_value or "").strip()
    if not raw_value:
        return None
    tokens = [token.strip().upper() for token in raw_value.split(",") if token.strip()]
    if not tokens:
        return None
    invalid = [token for token in tokens if not re.fullmatch(r"[A-Z0-9]{1,5}", token)]
    if invalid:
        mark_parse_error(
            f"{field_name} contains invalid CCD code(s): {', '.join(invalid)}. Use comma-separated CCD IDs."
        )
        return None
    return tokens


def render_msa_source_inputs(
    label: str,
    key_prefix: str,
    *,
    help_text: Optional[str] = None,
) -> Tuple[Optional[str], Optional[str]]:
    mode = st.selectbox(
        f"{label} Source",
        MSA_SOURCE_OPTIONS,
        key=f"{key_prefix}_source_mode",
        help=help_text,
    )
    if mode == "Unset (AF3 default)":
        return None, None
    if mode == 'Explicit empty string ("")':
        return "", None
    if mode == "Inline A3M":
        value = st.text_area(
            f"{label} (A3M inline)",
            key=f"{key_prefix}_inline",
            height=120,
            placeholder=">query\nSEQUENCE...\n",
        )
        return (value if value != "" else None), None

    path_value = st.text_input(
        f"{label} Path",
        key=f"{key_prefix}_path",
        placeholder="path/to/file.a3m",
    )
    return None, (path_value.strip() or None)


def render_json_array_optional_field(
    label: str,
    key_prefix: str,
    *,
    placeholder: str = "[]",
    help_text: Optional[str] = None,
) -> Optional[List[Any]]:
    raw_value = st.text_area(
        label,
        key=f"{key_prefix}_json",
        value="",
        height=96,
        placeholder=placeholder,
        help=help_text,
    )
    return parse_json_array_input(raw_value, label)


def render_protein_templates_input(index: int) -> Optional[List[Any]]:
    mode = st.selectbox(
        f"Templates for Protein {index+1}",
        ["Unset (omit field)", "Explicit empty list []", "Custom JSON array"],
        key=f"protein_templates_mode_{index}",
        help=(
            "Unset lets AF3 decide template handling. "
            "Explicit [] requests template-free mode. "
            "Custom JSON array expects AF3 template objects."
        ),
    )
    custom_value = ""
    if mode == "Custom JSON array":
        custom_value = st.text_area(
            f"Templates JSON for Protein {index+1}",
            key=f"protein_templates_{index}",
            value="",
            height=120,
            placeholder='[{"mmcifPath":"template.cif","queryIndices":[0],"templateIndices":[4]}]',
        )
    return parse_optional_json_array_with_mode(mode, custom_value, f"Protein {index+1} templates")


def render_sidebar_summary(
    *,
    num_proteins: int,
    num_rna: int,
    num_dna: int,
    num_ligands: int,
    covalent_count: int,
    covalent_ready_count: int,
) -> None:
    with st.sidebar:
        st.markdown("### Pipeline Summary")
        st.caption("AF3 input schema aligned with version 4 JSON fields.")
        col1, col2 = st.columns(2)
        col1.metric("Proteins", num_proteins)
        col2.metric("Ligands", num_ligands)
        col3, col4 = st.columns(2)
        col3.metric("RNA", num_rna)
        col4.metric("DNA", num_dna)
        st.metric("Covalent Ligands", f"{covalent_ready_count}/{covalent_count} finalized")
        st.markdown("---")
        st.markdown("### AF3 Docs")
        st.markdown(f"- [Input JSON schema]({AF3_INPUT_DOCS_URL})")
        st.markdown("- `version=4` enabled")
        st.markdown("- `userCCD` / `userCCDPath` supported")


def render_af3_advanced_options() -> Dict[str, Any]:
    with st.expander("AF3 Advanced Options (schema v4)", expanded=False):
        st.caption(
            "These options map to AF3 top-level JSON fields and advanced bonding/custom CCD controls. "
            "Covalent ligand workflow still generates `bondedAtomPairs` and `userCCD` automatically."
        )

        manual_bonds_raw = st.text_area(
            "Additional bondedAtomPairs (JSON array, optional)",
            key="manual_bonded_atom_pairs",
            value="",
            height=96,
            placeholder='[[["A",42,"SG"],["L",1,"C1"]]]',
            help="Appends to any covalent bonds generated by the ligand workflow.",
        )
        manual_bonded_atom_pairs = parse_json_array_input(
            manual_bonds_raw,
            "Additional bondedAtomPairs",
        )

        custom_ccd_mode = st.radio(
            "Manual custom CCD source (optional)",
            ["None", "Inline mmCIF (userCCD)", "Path (userCCDPath)"],
            key="manual_custom_ccd_mode",
            horizontal=False,
            help="Use this for non-covalent custom ligands or external CCD definitions.",
        )

        manual_user_ccd = None
        manual_user_ccd_path = None
        if custom_ccd_mode == "Inline mmCIF (userCCD)":
            raw_user_ccd = st.text_area(
                "Inline userCCD mmCIF content",
                key="manual_userccd",
                value="",
                height=180,
                placeholder="data_MYCCD\n#\n...",
            )
            manual_user_ccd = raw_user_ccd.strip() or None
        elif custom_ccd_mode == "Path (userCCDPath)":
            manual_user_ccd_path = normalize_optional_text(
                st.text_input(
                    "userCCDPath",
                    key="manual_userccd_path",
                    placeholder="path/to/custom_components.cif",
                )
            )

    return {
        "manual_bonded_atom_pairs": manual_bonded_atom_pairs,
        "manual_user_ccd": manual_user_ccd,
        "manual_user_ccd_path": manual_user_ccd_path,
    }


def iter_entity_labels() -> Iterator[str]:
    """Yield entity labels in spreadsheet style: A..Z, AA..AZ, ..."""
    alphabet = string.ascii_uppercase
    index = 0

    while True:
        current = index
        chars: List[str] = []
        while True:
            current, remainder = divmod(current, 26)
            chars.append(alphabet[remainder])
            if current == 0:
                break
            current -= 1
        yield "".join(reversed(chars))
        index += 1


def take_entity_labels(label_iter: Iterator[str], count: int) -> List[str]:
    return [next(label_iter) for _ in range(count)]


def parse_model_seeds(raw_value: str) -> List[int]:
    valid_seeds: List[int] = []
    invalid_tokens: List[str] = []

    for token in (raw_value or "").split(","):
        token = token.strip()
        if not token:
            continue
        try:
            valid_seeds.append(int(token))
        except ValueError:
            invalid_tokens.append(token)

    if invalid_tokens:
        st.warning(
            "Ignored invalid model seed values: " + ", ".join(invalid_tokens)
        )

    if not valid_seeds:
        st.warning("No valid model seeds were provided. Falling back to `[1]`.")
        return [1]

    return valid_seeds


def sanitize_filename_component(value: str, fallback: str = "alphafold3_job") -> str:
    safe_value = re.sub(r"[^a-zA-Z0-9._-]+", "_", (value or "").strip().lower())
    safe_value = safe_value.strip("._-")
    return safe_value or fallback


def parse_labeled_index(value: str) -> Optional[Tuple[str, int]]:
    match = re.fullmatch(r"([A-Za-z]+)(\d+)", value or "")
    if not match:
        return None
    return match.group(1), int(match.group(2))


def build_entity_sequence_lookup(
    proteins: List[ProteinSequence],
    rna: List[RNASequence],
    dna: List[DNASequence],
) -> Dict[str, str]:
    lookup: Dict[str, str] = {}
    for collection in (proteins, rna, dna):
        for entity in collection:
            for label in entity.id:
                lookup[label] = entity.sequence
    return lookup


def validate_inputs(
    job_name: str,
    proteins: List[ProteinSequence],
    rna: List[RNASequence],
    dna: List[DNASequence],
    ligands: List[Dict],
    *,
    manual_user_ccd: Optional[str] = None,
    manual_user_ccd_path: Optional[str] = None,
) -> bool:
    is_valid = True

    if st.session_state.get("_af3_parse_error"):
        st.error("Resolve the input parsing errors shown above before generating JSON.")
        is_valid = False

    if not (job_name or "").strip():
        st.error("Job name is required.")
        is_valid = False

    if not (proteins or rna or dna or ligands):
        st.error("Add at least one entity before generating JSON.")
        is_valid = False

    for label, entities in (("Protein", proteins), ("RNA", rna), ("DNA", dna)):
        for index, entity in enumerate(entities, start=1):
            if not (entity.sequence or "").strip():
                st.error(f"{label} {index} sequence is empty.")
                is_valid = False

    for index, entity in enumerate(proteins, start=1):
        protein_idx = index - 1
        unpaired_mode = st.session_state.get(f"protein_unpaired_msa_{protein_idx}_source_mode")
        paired_mode = st.session_state.get(f"protein_paired_msa_{protein_idx}_source_mode")
        templates_mode = st.session_state.get(f"protein_templates_mode_{protein_idx}")

        if unpaired_mode == "Inline A3M" and entity.unpaired_msa is None:
            st.error(f"Protein {index} unpaired MSA source is Inline A3M but no content was provided.")
            is_valid = False
        if unpaired_mode == "Path" and entity.unpaired_msa_path is None:
            st.error(f"Protein {index} unpaired MSA source is Path but no path was provided.")
            is_valid = False
        if paired_mode == "Inline A3M" and entity.paired_msa is None:
            st.error(f"Protein {index} paired MSA source is Inline A3M but no content was provided.")
            is_valid = False
        if paired_mode == "Path" and entity.paired_msa_path is None:
            st.error(f"Protein {index} paired MSA source is Path but no path was provided.")
            is_valid = False
        if templates_mode == "Custom JSON array" and entity.templates is None:
            st.error(f"Protein {index} templates mode is Custom JSON array but no valid JSON array was provided.")
            is_valid = False

        if entity.unpaired_msa is not None and entity.unpaired_msa_path is not None:
            st.error(f"Protein {index} cannot set both unpairedMsa and unpairedMsaPath.")
            is_valid = False
        if entity.paired_msa is not None and entity.paired_msa_path is not None:
            st.error(f"Protein {index} cannot set both pairedMsa and pairedMsaPath.")
            is_valid = False

        has_unpaired = entity.unpaired_msa is not None or entity.unpaired_msa_path is not None
        has_paired = entity.paired_msa is not None or entity.paired_msa_path is not None
        if has_unpaired != has_paired:
            st.error(
                f"Protein {index} must specify both paired and unpaired MSA fields (or omit both). "
                'Use explicit empty string mode ("") when you intentionally want one side empty.'
            )
            is_valid = False

    for index, entity in enumerate(rna, start=1):
        rna_idx = index - 1
        rna_unpaired_mode = st.session_state.get(f"rna_unpaired_msa_{rna_idx}_source_mode")
        if rna_unpaired_mode == "Inline A3M" and entity.unpaired_msa is None:
            st.error(f"RNA {index} unpaired MSA source is Inline A3M but no content was provided.")
            is_valid = False
        if rna_unpaired_mode == "Path" and entity.unpaired_msa_path is None:
            st.error(f"RNA {index} unpaired MSA source is Path but no path was provided.")
            is_valid = False
        if entity.unpaired_msa is not None and entity.unpaired_msa_path is not None:
            st.error(f"RNA {index} cannot set both unpairedMsa and unpairedMsaPath.")
            is_valid = False

    manual_custom_ccd_mode = st.session_state.get("manual_custom_ccd_mode")
    if manual_custom_ccd_mode == "Inline mmCIF (userCCD)" and not manual_user_ccd:
        st.error("Manual custom CCD mode is set to inline userCCD, but no mmCIF content was provided.")
        is_valid = False
    if manual_custom_ccd_mode == "Path (userCCDPath)" and not manual_user_ccd_path:
        st.error("Manual custom CCD mode is set to userCCDPath, but no path was provided.")
        is_valid = False

    if manual_user_ccd and manual_user_ccd_path:
        st.error("Only one of manual inline userCCD or userCCDPath can be set.")
        is_valid = False

    for index, ligand_data in enumerate(ligands, start=1):
        if (
            ligand_data["covalent_requested"]
            and ligand_data["covalent_allowed"]
            and not ligand_data["covalent_finalized"]
        ):
            st.error(
                f"Ligand {index} has covalent mode enabled but the covalent workflow is not finalized."
            )
            is_valid = False

        if not ligand_data["covalent_finalized"]:
            has_smiles = bool((ligand_data["ligand"].smiles or "").strip())
            has_ccd_codes = bool(ligand_data["ligand"].ccd_codes)
            if has_smiles and has_ccd_codes:
                st.error(f"Ligand {index} cannot define both SMILES and CCD codes.")
                is_valid = False
            if not has_smiles and not has_ccd_codes:
                st.error(f"Ligand {index} requires either a SMILES string or CCD code(s).")
                is_valid = False

    return is_valid


def generate_protein_inputs(count: int, label_iter: Iterator[str]) -> List[ProteinSequence]:
    entity_data: List[ProteinSequence] = []
    if count == 0:
        st.info("No protein entities configured.")
        return entity_data

    for i in range(count):
        st.markdown(f"### Protein {i+1}")
        top_col1, top_col2 = st.columns([1, 2], gap="large")
        with top_col1:
            num_copies = int(
                st.number_input(
                    f"Copies for Protein {i+1}",
                    min_value=1,
                    step=1,
                    value=1,
                    key=f"protein_copies_{i}",
                )
            )
            entity_labels = take_entity_labels(label_iter, num_copies)
            st.caption(f"Assigned labels: {', '.join(entity_labels)}")
        with top_col2:
            description = normalize_optional_text(
                st.text_input(
                    f"Description for Protein {i+1} (optional)",
                    key=f"protein_description_{i}",
                    placeholder="Optional AF3 entity description (v4)",
                )
            )
            sequence = st.text_area(
                f"Protein Sequence {i+1}",
                key=f"protein_sequence_{i}",
                height=100,
                placeholder="MSEQNNTEMTFQIQRIYTKDISFEAPNAPHVFQ...",
            )

        with st.expander(f"Protein {i+1} Optional AF3 Fields", expanded=False):
            modifications = render_json_array_optional_field(
                f"Modifications (JSON array) for Protein {i+1}",
                f"protein_modifications_{i}",
                placeholder='[{"ptmType":"CCD_SEP","ptmPosition":15}]',
                help_text="Leave blank to omit. Enter [] to include an explicit empty list.",
            )

            st.markdown("#### MSA Controls")
            st.caption(
                "AF3 treats omitted MSA fields differently from explicit empty strings. "
                "Use the source selectors to control this precisely."
            )
            msa_col1, msa_col2 = st.columns(2, gap="large")
            with msa_col1:
                unpaired_msa, unpaired_msa_path = render_msa_source_inputs(
                    f"Unpaired MSA for Protein {i+1}",
                    f"protein_unpaired_msa_{i}",
                    help_text="Choose unset, explicit empty string, inline A3M, or a file path.",
                )
            with msa_col2:
                paired_msa, paired_msa_path = render_msa_source_inputs(
                    f"Paired MSA for Protein {i+1}",
                    f"protein_paired_msa_{i}",
                    help_text="Choose unset, explicit empty string, inline A3M, or a file path.",
                )

            st.markdown("#### Template Controls")
            templates = render_protein_templates_input(i)

        entity_data.append(
            ProteinSequence(
                entity_labels,
                sequence.strip(),
                modifications=modifications,
                unpaired_msa=unpaired_msa,
                unpaired_msa_path=unpaired_msa_path,
                paired_msa=paired_msa,
                paired_msa_path=paired_msa_path,
                templates=templates,
                description=description,
            )
        )
        st.write("---")
    return entity_data


def generate_rna_inputs(count: int, label_iter: Iterator[str]) -> List[RNASequence]:
    entity_data: List[RNASequence] = []
    if count == 0:
        st.info("No RNA entities configured.")
        return entity_data

    for i in range(count):
        st.markdown(f"### RNA {i+1}")
        top_col1, top_col2 = st.columns([1, 2], gap="large")
        with top_col1:
            num_copies = int(
                st.number_input(
                    f"Copies for RNA {i+1}",
                    min_value=1,
                    step=1,
                    value=1,
                    key=f"rna_copies_{i}",
                )
            )
            entity_labels = take_entity_labels(label_iter, num_copies)
            st.caption(f"Assigned labels: {', '.join(entity_labels)}")
        with top_col2:
            description = normalize_optional_text(
                st.text_input(
                    f"Description for RNA {i+1} (optional)",
                    key=f"rna_description_{i}",
                    placeholder="Optional AF3 entity description (v4)",
                )
            )
            sequence = st.text_area(
                f"RNA Sequence {i+1}",
                key=f"rna_sequence_{i}",
                height=96,
                placeholder="AUGCUA...",
            )

        with st.expander(f"RNA {i+1} Optional AF3 Fields", expanded=False):
            modifications = render_json_array_optional_field(
                f"Modifications (JSON array) for RNA {i+1}",
                f"rna_modifications_{i}",
                placeholder='[{"modificationType":"CCD_PSU","basePosition":10}]',
                help_text="Leave blank to omit. Enter [] to include an explicit empty list.",
            )
            unpaired_msa, unpaired_msa_path = render_msa_source_inputs(
                f"Unpaired MSA for RNA {i+1}",
                f"rna_unpaired_msa_{i}",
                help_text="AF3 RNA supports unpaired MSA inline/path or explicit empty string.",
            )

        entity_data.append(
            RNASequence(
                entity_labels,
                sequence.strip(),
                modifications=modifications,
                unpaired_msa=unpaired_msa,
                unpaired_msa_path=unpaired_msa_path,
                description=description,
            )
        )
        st.write("---")
    return entity_data


def generate_dna_inputs(count: int, label_iter: Iterator[str]) -> List[DNASequence]:
    entity_data: List[DNASequence] = []
    if count == 0:
        st.info("No DNA entities configured.")
        return entity_data

    for i in range(count):
        st.markdown(f"### DNA {i+1}")
        top_col1, top_col2 = st.columns([1, 2], gap="large")
        with top_col1:
            num_copies = int(
                st.number_input(
                    f"Copies for DNA {i+1}",
                    min_value=1,
                    step=1,
                    value=1,
                    key=f"dna_copies_{i}",
                )
            )
            entity_labels = take_entity_labels(label_iter, num_copies)
            st.caption(f"Assigned labels: {', '.join(entity_labels)}")
        with top_col2:
            description = normalize_optional_text(
                st.text_input(
                    f"Description for DNA {i+1} (optional)",
                    key=f"dna_description_{i}",
                    placeholder="Optional AF3 entity description (v4)",
                )
            )
            sequence = st.text_area(
                f"DNA Sequence {i+1}",
                key=f"dna_sequence_{i}",
                height=96,
                placeholder="ATGCGT...",
            )

        with st.expander(f"DNA {i+1} Optional AF3 Fields", expanded=False):
            modifications = render_json_array_optional_field(
                f"Modifications (JSON array) for DNA {i+1}",
                f"dna_modifications_{i}",
                placeholder='[{"modificationType":"CCD_5CM","basePosition":5}]',
                help_text="Leave blank to omit. Enter [] to include an explicit empty list.",
            )

        entity_data.append(
            DNASequence(
                entity_labels,
                sequence.strip(),
                modifications=modifications,
                description=description,
            )
        )
        st.write("---")
    return entity_data


def generate_ligand_inputs(
    count: int,
    label_iter: Iterator[str],
    proteins: List[ProteinSequence],
    rna: List[RNASequence],
    dna: List[DNASequence],
) -> List[Dict]:
    entity_data: List[Dict] = []
    if count == 0:
        st.info("No ligand entities configured.")
        return entity_data

    if "ligand_bonds" not in st.session_state:
        st.session_state["ligand_bonds"] = {}
    if "ligand_userccds" not in st.session_state:
        st.session_state["ligand_userccds"] = {}

    entity_sequence_lookup = build_entity_sequence_lookup(proteins, rna, dna)
    all_entity_labels = list(entity_sequence_lookup.keys())

    for i in range(count):
        bond = st.session_state["ligand_bonds"].get(i)
        userccd = st.session_state["ligand_userccds"].get(i)

        num_copies = int(
            st.number_input(
                f"Number of Copies for Ligand {i+1}",
                min_value=1,
                step=1,
                value=1,
                key=f"ligand_copies_{i}",
            )
        )
        entity_labels = take_entity_labels(label_iter, num_copies)
        st.markdown(f"### Ligand {i+1}")
        top_col1, top_col2 = st.columns([1, 2], gap="large")
        with top_col1:
            st.caption(f"Assigned labels: {', '.join(entity_labels)}")
            covalent_requested = st.checkbox(
                f"Enable Covalent Binding for Ligand {i+1}",
                value=(bond is not None),
                key=f"covalent_{i}",
            )
        with top_col2:
            description = normalize_optional_text(
                st.text_input(
                    f"Description for Ligand {i+1} (optional)",
                    key=f"ligand_description_{i}",
                    placeholder="Optional AF3 entity description (v4)",
                )
            )
            ligand_input_mode = st.radio(
                f"Ligand {i+1} Input Mode",
                ["SMILES", "CCD Codes"],
                key=f"ligand_mode_{i}",
                horizontal=True,
                help="Use SMILES for standard ligands/covalent workflow or CCD codes for known components/ions.",
            )

        covalent_allowed = bool(all_entity_labels) and count == 1 and num_copies == 1
        if covalent_requested and not covalent_allowed:
            st.warning(
                "Covalent binding currently requires exactly one ligand copy and at least one protein/RNA/DNA entity. "
                "This ligand will be treated as a regular (non-covalent) ligand until those conditions are met."
            )
            bond = None
            userccd = None
            st.session_state["ligand_bonds"][i] = None
            st.session_state["ligand_userccds"][i] = None

        covalent_active = covalent_requested and covalent_allowed
        effective_ligand_input_mode = "SMILES" if covalent_active else ligand_input_mode
        if covalent_active and ligand_input_mode != "SMILES":
            st.info("Covalent workflow requires SMILES input. The SMILES mode is used for this ligand.")

        smiles = ""
        ccd_codes = None
        if effective_ligand_input_mode == "SMILES":
            smiles = st.text_input(
                f"Ligand SMILES {i+1}",
                key=f"ligand_smiles_{i}",
                placeholder="CC(=O)NC1=CC=CC=C1",
            ).strip()

            if st.button(f"Render Molecule {i+1}", key=f"render_molecule_{i}"):
                if not smiles:
                    st.error(f"Ligand {i+1} SMILES is required before rendering.")
                else:
                    try:
                        viewer_html = st.session_state["converter"].first_step(smiles)
                    except ValueError as exc:
                        st.error(str(exc))
                    else:
                        if viewer_html:
                            components.html(viewer_html, height=450)
        else:
            ccd_codes = parse_ccd_codes(
                st.text_input(
                    f"CCD Codes for Ligand {i+1} (comma-separated)",
                    key=f"ligand_ccd_codes_{i}",
                    placeholder="ATP, MG",
                    help="Use AF3 CCD component identifiers. Multiple codes are allowed for a multi-component ligand.",
                ),
                f"Ligand {i+1} CCD codes",
            )

        if covalent_requested and covalent_allowed:
            st.write("### Covalent Binding Options")
            st.caption("Ligand atom indices shown in the viewer are 0-based.")
            with st.expander("Covalent Binding Workflow", expanded=True):
                tab_define, tab_list = st.tabs(["By Indices", "Full Atom List"])

                with tab_define:
                    st.write("#### Define Leaving Group by Atom Indices")
                    st.write("Select the bond to break to define the leaving group.")
                    atom_idx1 = int(
                        st.number_input(
                            f"Ligand {i+1}: Atom Index 1",
                            min_value=0,
                            step=1,
                            value=0,
                            key=f"atom_idx1_{i}",
                        )
                    )
                    atom_idx2 = int(
                        st.number_input(
                            f"Ligand {i+1}: Atom Index 2",
                            min_value=0,
                            step=1,
                            value=1,
                            key=f"atom_idx2_{i}",
                        )
                    )

                    if st.button(f"Split Bond at Indices for Ligand {i+1}", key=f"split_bond_{i}"):
                        try:
                            leaving_group_atoms, viewer_html = st.session_state["converter"].second_step(
                                atom_idx1, atom_idx2
                            )
                            if viewer_html:
                                components.html(viewer_html, height=450)
                            if leaving_group_atoms:
                                cleaned_html = st.session_state["converter"].third_step(leaving_group_atoms)
                                if cleaned_html:
                                    st.write("Processed ligand after removing the leaving group:")
                                    components.html(cleaned_html, height=450)
                        except ValueError as exc:
                            st.error(str(exc))

                with tab_list:
                    st.write("#### Define Leaving Group by Listing Atom Indices")
                    st.write("List all atoms that should be removed (comma-separated).")
                    leaving_group_atoms_text = st.text_input(
                        f"Leaving Group Atoms (comma-separated) for Ligand {i+1}",
                        value="",
                        key=f"leaving_group_atoms_{i}",
                    )
                    leaving_group_atoms = [
                        int(idx.strip())
                        for idx in leaving_group_atoms_text.split(",")
                        if idx.strip().isdigit()
                    ]
                    if st.button(f"Remove Group from Atom List {i+1}", key=f"remove_group_{i}"):
                        try:
                            viewer_html = st.session_state["converter"].third_step(leaving_group_atoms)
                        except ValueError as exc:
                            st.error(str(exc))
                        else:
                            if viewer_html:
                                components.html(viewer_html, height=450)

                st.write("#### Bond Details")
                final_labels = list((st.session_state["converter"].final_labels or {}).values())
                if not final_labels:
                    st.info(
                        "Complete one of the leaving-group steps above before choosing the ligand atom for the covalent bond."
                    )
                else:
                    st.write("##### Ligand")
                    target_atom = st.selectbox(
                        f"Select Atom Index for Ligand {i+1}",
                        final_labels,
                        key=f"ligand_atom_idx_{i}",
                    )

                    st.write("##### Protein/RNA/DNA")
                    entity_to_bind = st.selectbox(
                        f"Select Entity to Bind for Ligand {i+1}",
                        all_entity_labels,
                        key=f"entity_bind_{i}",
                    )

                    entity_sequence = entity_sequence_lookup.get(entity_to_bind, "")
                    residue_options = [
                        f"{residue}{index + 1}" for index, residue in enumerate(entity_sequence)
                    ]

                    if not residue_options:
                        st.warning(
                            f"Entity {entity_to_bind} does not have a sequence yet. Add the sequence first to finalize the bond."
                        )
                    else:
                        entity_residue = st.selectbox(
                            f"Select Residue of {entity_to_bind}",
                            residue_options,
                            key=f"entity_residue_{i}",
                        )
                        entity_atom_name = st.text_input(
                            f"CCD Atom Name for {entity_to_bind}",
                            key=f"entity_atom_name_{i}",
                        ).strip()

                        if st.button(f"Finalize Covalent Bond {i+1}", key=f"finalize_covalent_{i}"):
                            residue_info = parse_labeled_index(entity_residue)
                            if residue_info is None:
                                st.error("Could not parse the selected residue.")
                            elif not entity_atom_name:
                                st.error("CCD Atom Name is required to finalize the covalent bond.")
                            else:
                                _, residue_index = residue_info
                                try:
                                    userccd = st.session_state["converter"].fourth_step(entity_labels[0])
                                except ValueError as exc:
                                    st.error(str(exc))
                                else:
                                    bond = [
                                        [entity_to_bind, residue_index, entity_atom_name],
                                        [entity_labels[0], 1, target_atom],
                                    ]
                                    st.session_state["ligand_bonds"][i] = bond
                                    st.session_state["ligand_userccds"][i] = userccd
                                    st.success("Covalent bond data finalized.")
        elif not covalent_requested:
            st.session_state["ligand_bonds"][i] = None
            st.session_state["ligand_userccds"][i] = None
            bond = None
            userccd = None

        covalent_finalized = bond is not None and userccd is not None
        if covalent_finalized:
            ligand = LigandSequence(
                id=entity_labels,
                ccd_codes=entity_labels,
                smiles=None,
                description=description,
            )
        elif effective_ligand_input_mode == "CCD Codes":
            ligand = LigandSequence(
                id=entity_labels,
                ccd_codes=ccd_codes,
                smiles=None,
                description=description,
            )
        else:
            ligand = LigandSequence(
                id=entity_labels,
                ccd_codes=None,
                smiles=(smiles or None),
                description=description,
            )

        entity_data.append(
            {
                "ligand": ligand,
                "bond": bond,
                "userccd": userccd,
                "covalent_requested": covalent_requested,
                "covalent_allowed": covalent_allowed,
                "covalent_finalized": covalent_finalized,
                "effective_input_mode": effective_ligand_input_mode,
            }
        )
        st.write("---")

    return entity_data


def main():
    """
    Main function that sets up the AlphaFold3 GUI.
    It collects user inputs, processes them, and generates JSON for AlphaFold3.
    """
    st.set_page_config(
        page_title="AlphaFold3 GUI",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_app_styles()

    st.markdown(
        """
        <div class="af3-hero">
            <h2>AlphaFold 3 Input Builder</h2>
            <p>
                Build AF3 input JSON for proteins, nucleic acids, and ligands with a guided pipeline.
                Optional fields are omitted by default, and schema-sensitive fields such as MSA/template controls
                support explicit empty values when AF3 expects them.
            </p>
            <div class="af3-chip-row">
                <span class="af3-chip">AF3 JSON v4</span>
                <span class="af3-chip">Covalent Ligand Workflow Preserved</span>
                <span class="af3-chip">Custom userCCD / userCCDPath</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        f"Reference: Google DeepMind AlphaFold 3 input schema docs ({AF3_INPUT_DOCS_URL})."
    )

    if "converter" not in st.session_state:
        st.session_state["converter"] = CcdConverter()

    reset_parse_error_flag()

    tab_setup, tab_entities, tab_output = st.tabs(
        ["1. Job Setup", "2. Entities", "3. Output & Export"]
    )

    with tab_setup:
        setup_col1, setup_col2 = st.columns([1.35, 1], gap="large")
        with setup_col1:
            st.subheader("Job Details")
            job_name = st.text_input("Job Name", value="MyAlphaFoldJob", key="job_name")
            model_seeds_text = st.text_area(
                "Model Seeds (comma-separated integers)",
                value="1, 2",
                key="model_seeds",
                height=80,
                help="AF3 supports a list of seeds. Invalid tokens are ignored with a warning.",
            )
            model_seeds = parse_model_seeds(model_seeds_text)

        with setup_col2:
            st.subheader("Entity Counts")
            count_col1, count_col2 = st.columns(2)
            with count_col1:
                num_proteins = int(
                    st.number_input(
                        "Proteins",
                        min_value=0,
                        step=1,
                        value=0,
                        key="num_proteins",
                    )
                )
                num_rna = int(
                    st.number_input(
                        "RNA",
                        min_value=0,
                        step=1,
                        value=0,
                        key="num_rna",
                    )
                )
            with count_col2:
                num_dna = int(
                    st.number_input(
                        "DNA",
                        min_value=0,
                        step=1,
                        value=0,
                        key="num_dna",
                    )
                )
                num_ligands = int(
                    st.number_input(
                        "Ligands",
                        min_value=0,
                        step=1,
                        value=0,
                        key="num_ligands",
                    )
                )

        advanced_options = render_af3_advanced_options()

        with st.expander("Quick Tips", expanded=False):
            st.write("- Leave optional JSON array fields blank to omit them from the final JSON.")
            st.write('- Use explicit empty modes (`""` or `[]`) only when you want AF3 to see those exact values.')
            st.write("- Covalent ligand mode still supports one ligand with one copy at a time.")
            st.write("- If covalent workflow generates `userCCD`, do not also set manual `userCCD/userCCDPath`.")

    entity_label_iter = iter_entity_labels()
    with tab_entities:
        st.caption(
            "Configure entities in any visible tab. Labels are assigned globally across all entities "
            "in AF3 sequence order (proteins, RNA, DNA, ligands)."
        )
        protein_tab, rna_tab, dna_tab, ligand_tab = st.tabs(
            [
                f"Proteins ({num_proteins})",
                f"RNA ({num_rna})",
                f"DNA ({num_dna})",
                f"Ligands ({num_ligands})",
            ]
        )

        with protein_tab:
            proteins = generate_protein_inputs(num_proteins, entity_label_iter)
        with rna_tab:
            rna = generate_rna_inputs(num_rna, entity_label_iter)
        with dna_tab:
            dna = generate_dna_inputs(num_dna, entity_label_iter)
        with ligand_tab:
            ligands = generate_ligand_inputs(num_ligands, entity_label_iter, proteins, rna, dna)

    covalent_requested_count = sum(1 for ligand_data in ligands if ligand_data["covalent_requested"])
    covalent_finalized_count = sum(1 for ligand_data in ligands if ligand_data["covalent_finalized"])
    render_sidebar_summary(
        num_proteins=num_proteins,
        num_rna=num_rna,
        num_dna=num_dna,
        num_ligands=num_ligands,
        covalent_count=covalent_requested_count,
        covalent_ready_count=covalent_finalized_count,
    )

    with tab_output:
        st.subheader("Generated AF3 JSON")
        metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
        metric_col1.metric("Sequences", len(proteins) + len(rna) + len(dna) + len(ligands))
        metric_col2.metric("Model Seeds", len(model_seeds))
        metric_col3.metric("Covalent Finalized", covalent_finalized_count)
        metric_col4.metric("JSON Version", 4)
        st.caption(
            "Click Generate JSON after completing any covalent ligand workflow. "
            "The export preserves explicit AF3 empty-string/list values you selected."
        )

        if st.button("Generate JSON", key="generate_json", type="primary"):
            if not validate_inputs(
                job_name,
                proteins,
                rna,
                dna,
                ligands,
                manual_user_ccd=advanced_options["manual_user_ccd"],
                manual_user_ccd_path=advanced_options["manual_user_ccd_path"],
            ):
                st.stop()

            bonded_atom_pairs = [ligand_data["bond"] for ligand_data in ligands if ligand_data["bond"]]
            if advanced_options["manual_bonded_atom_pairs"]:
                bonded_atom_pairs.extend(advanced_options["manual_bonded_atom_pairs"])

            user_ccd_entries = [ligand_data["userccd"] for ligand_data in ligands if ligand_data["userccd"]]
            if len(user_ccd_entries) > 1:
                st.warning("Multiple covalent user CCD entries were detected. Only the first entry will be exported.")

            covalent_user_ccd = user_ccd_entries[0] if user_ccd_entries else None
            manual_user_ccd = advanced_options["manual_user_ccd"]
            manual_user_ccd_path = advanced_options["manual_user_ccd_path"]

            if covalent_user_ccd and (manual_user_ccd or manual_user_ccd_path):
                st.error(
                    "Covalent workflow generated `userCCD`. Remove manual `userCCD/userCCDPath` to avoid conflicts."
                )
                st.stop()

            try:
                output_json = JSONGenerator(
                    name=job_name.strip(),
                    model_seeds=model_seeds,
                    sequences=proteins + rna + dna + [ligand_data["ligand"] for ligand_data in ligands],
                    bonded_atom_pairs=bonded_atom_pairs or None,
                    user_ccd=covalent_user_ccd or manual_user_ccd,
                    user_ccd_path=manual_user_ccd_path if not covalent_user_ccd else None,
                    version=4,
                ).generate_json()
            except ValueError as exc:
                st.error(str(exc))
                st.stop()

            st.success("AF3 input JSON generated.")
            st.json(output_json)

            with st.expander("Raw JSON (formatted)", expanded=False):
                st.code(json.dumps(output_json, indent=4), language="json")

            json_string = json.dumps(output_json, indent=4)
            safe_job_name = sanitize_filename_component(job_name)
            st.download_button(
                label="Download JSON",
                data=json_string,
                file_name=f"alphafold3_config_{safe_job_name}.json",
                mime="application/json",
            )


if __name__ == "__main__":
    main()
