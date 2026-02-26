import json
import re
import string
from typing import Dict, Iterator, List, Optional, Tuple

import streamlit as st
import streamlit.components.v1 as components

from seqs import DNASequence, LigandSequence, ProteinSequence, RNASequence
from utils import CcdConverter, JSONGenerator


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


def parse_json_array_input(raw_value: str, field_name: str) -> List:
    raw_value = (raw_value or "").strip()
    if not raw_value:
        return []

    try:
        parsed = json.loads(raw_value)
    except json.JSONDecodeError:
        st.error(f"{field_name} must be valid JSON.")
        return []

    if not isinstance(parsed, list):
        st.error(f"{field_name} must be a JSON array (for example: [] or [{{...}}]).")
        return []

    return parsed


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
) -> bool:
    is_valid = True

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

        if not ligand_data["covalent_finalized"] and not (ligand_data["ligand"].smiles or "").strip():
            st.error(f"Ligand {index} requires a SMILES string.")
            is_valid = False

    return is_valid


def generate_protein_inputs(count: int, label_iter: Iterator[str]) -> List[ProteinSequence]:
    entity_data: List[ProteinSequence] = []
    for i in range(count):
        num_copies = int(
            st.number_input(
                f"Number of Copies for Protein {i+1}",
                min_value=1,
                step=1,
                value=1,
                key=f"protein_copies_{i}",
            )
        )
        entity_labels = take_entity_labels(label_iter, num_copies)

        st.subheader(f"Protein {i+1} (labels: {', '.join(entity_labels)})")
        sequence = st.text_input(f"Protein Sequence {i+1}", key=f"protein_sequence_{i}")
        modifications = parse_json_array_input(
            st.text_area(
                f"Modifications (JSON array) for Protein {i+1}",
                key=f"protein_modifications_{i}",
                value="[]",
            ),
            f"Protein {i+1} modifications",
        )
        unpaired_msa = st.text_input(f"Unpaired MSA for Protein {i+1}", key=f"protein_msa_{i}")
        unpaired_msa_path = st.text_input(
            f"Unpaired MSA Path for Protein {i+1}", key=f"protein_msa_path_{i}"
        )
        paired_msa = st.text_input(f"Paired MSA for Protein {i+1}", key=f"protein_paired_msa_{i}")
        paired_msa_path = st.text_input(
            f"Paired MSA Path for Protein {i+1}", key=f"protein_paired_msa_path_{i}"
        )
        templates = parse_json_array_input(
            st.text_area(
                f"Templates (JSON array) for Protein {i+1}",
                key=f"protein_templates_{i}",
                value="[]",
            ),
            f"Protein {i+1} templates",
        )

        entity_data.append(
            ProteinSequence(
                entity_labels,
                sequence.strip(),
                modifications,
                unpaired_msa.strip() or None,
                unpaired_msa_path.strip() or None,
                paired_msa.strip() or None,
                paired_msa_path.strip() or None,
                templates,
            )
        )
    return entity_data


def generate_rna_inputs(count: int, label_iter: Iterator[str]) -> List[RNASequence]:
    entity_data: List[RNASequence] = []
    for i in range(count):
        num_copies = int(
            st.number_input(
                f"Number of Copies for RNA {i+1}",
                min_value=1,
                step=1,
                value=1,
                key=f"rna_copies_{i}",
            )
        )
        entity_labels = take_entity_labels(label_iter, num_copies)

        st.subheader(f"RNA {i+1} (labels: {', '.join(entity_labels)})")
        sequence = st.text_input(f"RNA Sequence {i+1}", key=f"rna_sequence_{i}")
        modifications = parse_json_array_input(
            st.text_area(
                f"Modifications (JSON array) for RNA {i+1}",
                key=f"rna_modifications_{i}",
                value="[]",
            ),
            f"RNA {i+1} modifications",
        )

        unpaired_msa = st.text_input(f"Unpaired MSA for RNA {i+1}", key=f"rna_msa_{i}")
        unpaired_msa_path = st.text_input(f"Unpaired MSA Path for RNA {i+1}", key=f"rna_msa_path_{i}")

        entity_data.append(
            RNASequence(
                entity_labels,
                sequence.strip(),
                modifications,
                unpaired_msa.strip() or None,
                unpaired_msa_path.strip() or None,
            )
        )
    return entity_data


def generate_dna_inputs(count: int, label_iter: Iterator[str]) -> List[DNASequence]:
    entity_data: List[DNASequence] = []
    for i in range(count):
        num_copies = int(
            st.number_input(
                f"Number of Copies for DNA {i+1}",
                min_value=1,
                step=1,
                value=1,
                key=f"dna_copies_{i}",
            )
        )
        entity_labels = take_entity_labels(label_iter, num_copies)

        st.subheader(f"DNA {i+1} (labels: {', '.join(entity_labels)})")
        sequence = st.text_input(f"DNA Sequence {i+1}", key=f"dna_sequence_{i}")
        modifications = parse_json_array_input(
            st.text_area(
                f"Modifications (JSON array) for DNA {i+1}",
                key=f"dna_modifications_{i}",
                value="[]",
            ),
            f"DNA {i+1} modifications",
        )

        entity_data.append(DNASequence(entity_labels, sequence.strip(), modifications))
    return entity_data


def generate_ligand_inputs(
    count: int,
    label_iter: Iterator[str],
    proteins: List[ProteinSequence],
    rna: List[RNASequence],
    dna: List[DNASequence],
) -> List[Dict]:
    entity_data: List[Dict] = []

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
        st.subheader(f"Ligand {i+1} (labels: {', '.join(entity_labels)})")

        smiles = st.text_input(f"Ligand SMILES {i+1}", key=f"ligand_smiles_{i}").strip()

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

        covalent_requested = st.checkbox(
            f"Enable Covalent Binding for Ligand {i+1}",
            value=(bond is not None),
            key=f"covalent_{i}",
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
        ligand = LigandSequence(
            id=entity_labels,
            ccd_codes=entity_labels if covalent_finalized else None,
            smiles=None if covalent_finalized else (smiles or None),
        )

        entity_data.append(
            {
                "ligand": ligand,
                "bond": bond,
                "userccd": userccd,
                "covalent_requested": covalent_requested,
                "covalent_allowed": covalent_allowed,
                "covalent_finalized": covalent_finalized,
            }
        )

    return entity_data


def main():
    """
    Main function that sets up the AlphaFold3 GUI.
    It collects user inputs, processes them, and generates JSON for AlphaFold3.
    """
    st.set_page_config(
        page_title="AlphaFold3 GUI",
        layout="centered",
        initial_sidebar_state="auto",
    )

    st.title("AlphaFold3 GUI")
    st.write(
        "Create AlphaFold 3 input JSON files for proteins, nucleic acids, and ligands "
        "without manually editing JSON or mmCIF files."
    )
    st.write(
        "Covalent ligand support is handled step-by-step: render the ligand, define the leaving group, "
        "then finalize the bond and user CCD data."
    )

    with st.expander("Quick Tips", expanded=False):
        st.write("- Polymer modifications/templates fields expect JSON arrays (for example `[]`).")
        st.write("- Ligand covalent mode currently supports one ligand with one copy at a time.")
        st.write("- Click **Generate JSON** only after completing the covalent workflow.")

    if "converter" not in st.session_state:
        st.session_state["converter"] = CcdConverter()

    st.header("Job Details")
    job_name = st.text_input("Job Name", value="MyAlphaFoldJob", key="job_name")
    model_seeds_text = st.text_area(
        "Model Seeds (comma-separated integers)",
        value="1, 2",
        key="model_seeds",
    )
    model_seeds = parse_model_seeds(model_seeds_text)

    st.header("Number of Entities")
    num_proteins = int(
        st.number_input("Number of Protein Entities", min_value=0, step=1, value=0, key="num_proteins")
    )
    num_dna = int(st.number_input("Number of DNA Entities", min_value=0, step=1, value=0, key="num_dna"))
    num_rna = int(st.number_input("Number of RNA Entities", min_value=0, step=1, value=0, key="num_rna"))
    num_ligands = int(
        st.number_input("Number of Ligand Entities", min_value=0, step=1, value=0, key="num_ligands")
    )

    st.write("---")

    entity_label_iter = iter_entity_labels()

    st.header("Input Entity Details")
    proteins = generate_protein_inputs(num_proteins, entity_label_iter)
    rna = generate_rna_inputs(num_rna, entity_label_iter)
    dna = generate_dna_inputs(num_dna, entity_label_iter)
    ligands = generate_ligand_inputs(num_ligands, entity_label_iter, proteins, rna, dna)

    st.write("---")

    st.header("Generated JSON Output")
    if st.button("Generate JSON", key="generate_json"):
        if not validate_inputs(job_name, proteins, rna, dna, ligands):
            st.stop()

        bonded_atom_pairs = [ligand_data["bond"] for ligand_data in ligands if ligand_data["bond"]]
        user_ccd_entries = [ligand_data["userccd"] for ligand_data in ligands if ligand_data["userccd"]]
        if len(user_ccd_entries) > 1:
            st.warning("Multiple user CCD entries were detected. Only the first entry will be exported.")

        output_json = JSONGenerator(
            name=job_name.strip(),
            model_seeds=model_seeds,
            sequences=proteins + rna + dna + [ligand_data["ligand"] for ligand_data in ligands],
            bonded_atom_pairs=bonded_atom_pairs or None,
            user_ccd=user_ccd_entries[0] if user_ccd_entries else None,
        ).generate_json()

        st.json(output_json)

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
