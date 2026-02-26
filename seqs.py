class Sequence:
    """
    Base class for all sequence types in AlphaFold 3.
    """
    def __init__(self, id, sequence_type):
        self.id = id
        self.sequence_type = sequence_type

    def to_dict(self):
        raise NotImplementedError("Subclasses must implement the to_dict method.")


class ProteinSequence(Sequence):
    def __init__(
        self,
        id,
        sequence,
        modifications=None,
        unpaired_msa=None,
        unpaired_msa_path=None,
        paired_msa=None,
        paired_msa_path=None,
        templates=None,
        description=None,
    ):
        super().__init__(id, "protein")
        self.sequence = sequence
        self.modifications = modifications
        self.unpaired_msa = unpaired_msa
        self.unpaired_msa_path = unpaired_msa_path
        self.paired_msa = paired_msa
        self.paired_msa_path = paired_msa_path
        self.templates = templates
        self.description = description

    def to_dict(self):
        protein_dict = {
            "id": self.id,
            "sequence": self.sequence,
        }
        if self.description is not None:
            protein_dict["description"] = self.description
        if self.modifications is not None:
            protein_dict["modifications"] = self.modifications
        if self.unpaired_msa is not None:
            protein_dict["unpairedMsa"] = self.unpaired_msa
        if self.unpaired_msa_path is not None:
            protein_dict["unpairedMsaPath"] = self.unpaired_msa_path
        if self.paired_msa is not None:
            protein_dict["pairedMsa"] = self.paired_msa
        if self.paired_msa_path is not None:
            protein_dict["pairedMsaPath"] = self.paired_msa_path
        if self.templates is not None:
            protein_dict["templates"] = self.templates
        return {"protein": protein_dict}


class RNASequence(Sequence):
    def __init__(self, id, sequence, modifications=None, unpaired_msa=None, unpaired_msa_path=None, description=None):
        super().__init__(id, "rna")
        self.sequence = sequence
        self.modifications = modifications
        self.unpaired_msa = unpaired_msa
        self.unpaired_msa_path = unpaired_msa_path
        self.description = description

    def to_dict(self):
        rna_dict = {
            "id": self.id,
            "sequence": self.sequence,
        }
        if self.description is not None:
            rna_dict["description"] = self.description
        if self.modifications is not None:
            rna_dict["modifications"] = self.modifications
        if self.unpaired_msa is not None:
            rna_dict["unpairedMsa"] = self.unpaired_msa
        if self.unpaired_msa_path is not None:
            rna_dict["unpairedMsaPath"] = self.unpaired_msa_path
        return {"rna": rna_dict}


class DNASequence(Sequence):
    def __init__(self, id, sequence, modifications=None, description=None):
        super().__init__(id, "dna")
        self.sequence = sequence
        self.modifications = modifications
        self.description = description

    def to_dict(self):
        dna_dict = {
            "id": self.id,
            "sequence": self.sequence,
        }
        if self.description is not None:
            dna_dict["description"] = self.description
        if self.modifications is not None:
            dna_dict["modifications"] = self.modifications
        return {"dna": dna_dict}


class LigandSequence(Sequence):
    def __init__(self, id, ccd_codes=None, smiles=None, description=None):
        super().__init__(id, "ligand")
        self.ccd_codes = ccd_codes
        self.smiles = smiles
        self.description = description

    def to_dict(self):
        ligand_dict = {"ligand": {"id": self.id}}
        if self.ccd_codes is not None:
            ligand_dict["ligand"]["ccdCodes"] = self.ccd_codes
        if self.smiles is not None:
            ligand_dict["ligand"]["smiles"] = self.smiles
        if self.description is not None:
            ligand_dict["ligand"]["description"] = self.description
        return ligand_dict
