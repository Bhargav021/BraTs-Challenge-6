Hit enter to search or ESC to closeSearch

[Close Search](https://www.cancerimagingarchive.net/collection/brats-peds/#)

# BraTS-PEDs

![](https://www.cancerimagingarchive.net/wp-content/uploads/BRATS_banner_noCaption.png)

The Cancer Imaging Archive

# BraTS-PEDs \| The Brain Tumor Segmentation in Pediatric Magnetic Resonance Imaging

DOI: [10.7937/dx5c-tj86](https://www.cancerimagingarchive.net/collection/brats-peds/#citations) \|[Data Citation Required](https://www.cancerimagingarchive.net/collection/brats-peds/#citations)\|[10.5k Views](https://commons.datacite.org/doi.org/10.7937/dx5c-tj86)\| Image Collection

| Location | Species | Subjects | Data Types | Cancer Types | Size | External Resources | Updated |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Brain | Human | 457 | MR, Segmentation, Other, Demographic | Diffuse Midline Glioma | 32.7GB | Software/Source Code, Clinical, Genomics | 2025/12/19 |

## Abstract

![](https://www.cancerimagingarchive.net/wp-content/uploads/BRATS_banner_noCaption.png)

Pediatric central nervous system tumors are the leading cause of cancer-related mortality in children. Pediatric high-grade gliomas, particularly diffuse midline gliomas (DMGs), have a dismal prognosis, with five-year survival rates below 20%. The BraTS-PEDs dataset provides a comprehensive, multi-institutional, international resource focused on this disease. It includes 457 pediatric patients with high-grade gliomas, primarily DMGs, aggregated from major pediatric neuro-oncology consortia and institutions, including the Children’s Brain Tumor Network (CBTN), DMG/DIPG Registry, and multiple academic centers. The dataset contains multiparametric structural MRI, expert tumor segmentations, imaging acquisition parameters, demographic variables, and clinical outcomes such as overall and progression-free survival. By integrating standardized imaging, annotations, and clinical data, BraTS-PEDs enables reproducible research and accelerates translation of imaging science into clinical impact.

### [Detailed Description](https://www.cancerimagingarchive.net/collection/brats-peds/\#)

## Introduction

Pediatric brain tumors are the most common solid tumors in children and remain a leading cause of cancer-related mortality in the pediatric population. Accurate and reproducible tumor segmentation is critical for their characterization, guiding diagnosis, prognostication, and assessment of treatment response. Yet, only a limited number of automated segmentation methods have been specifically developed for pediatric brain tumors. Existing approaches have largely focused on delineating the T2-FLAIR hyperintense abnormality, commonly referred to as the whole tumor, without accounting for more detailed tumor subregions.

Over the past decade, the MICCAI Brain Tumor Segmentation ( _BraTS_) challenges have created a widely adopted benchmarking environment for adult gliomas, catalyzing the development and validation of advanced segmentation algorithms. However, comparable high-quality resources for pediatric populations have been lacking. To address this gap, the _BraTS-PEDs_ dataset introduces a dedicated pediatric neuro-oncology resource that leverages four routine MRI sequences, pre-contrast T1, post-contrast T1 (T1CE), T2, and T2-FLAIR, and provides expert-refined annotations of both whole tumor and relevant tumor subregions.

This dataset is unique in offering one of the first large-scale, multi-institutional, and standardized pediatric resources. The data is sourced from Children’s Brain Tumor Network (CBTN, [https://cbtn.org/](https://cbtn.org/)), DMG/DIPG Registry ( [https://dipgregistry.org/](https://dipgregistry.org/)), TCIA’s DFCI-BCH-BWH-PEDs-HGG Dataset (Boston Children’s Hospital) ( [https://www.cancerimagingarchive.net/collection/dfci-bch-bwh-peds-hgg/](https://www.cancerimagingarchive.net/collection/dfci-bch-bwh-peds-hgg/)), Duke University, Yale University. By publishing this dataset, we aim to promote innovation in algorithm development tailored to children, support the training of neuroradiologists in consistent tumor delineation, and enable outcome prediction. _BraTS-PEDs_ can serve as a benchmark reference that will accelerate translational research and improve clinical decision-making for pediatric brain tumors.

## Methods

### Subject Inclusion and Exclusion Criteria

The _BraTS-PEDs_ dataset includes pediatric subjects with histologically confirmed high-grade gliomas, encompassing high-grade astrocytomas and diffuse midline gliomas (DMGs). Within this group, both radiologically and histologically confirmed cases of diffuse intrinsic pontine glioma (DIPG) are represented. To ensure consistency, inclusion required the availability of all four conventional structural MRI sequences, i.e., T1, T1CE, T2, and T2-FLAIR, acquired at the treatment-naïve baseline imaging session, prior to surgery, radiation, or chemotherapy.

Exclusion criteria included imaging studies of insufficient quality for reliable tumor segmentation, such as those with significant motion or acquisition artifacts, as well as subjects younger than one month of age.

The dataset reflects a real-world pediatric high-grade glioma population by incorporating cases from multiple international institutions and consortia, thereby capturing the diversity of patient demographics, tumor locations, and clinical presentations observed in practice. However, several potential sources of bias should be noted. First, the dataset is overrepresented by cases from U.S. institutions and currently does not include international data, which may limit the diversity of imaging protocols and patient demographics. Second, there is a relative enrichment of DIPG cases due to their prevalence in pediatric trials, and a focus on treatment-naïve baseline imaging, which may underrepresent longitudinal treatment effects.

The dataset includes 457 pediatric patients with high-grade gliomas divided into:

- Training (n=257): mpMRI scans with expert-validated segmentation masks
- Validation (n=91): mpMRI scans without labels (used for leaderboard evaluation)
- Testing (n=109): Hidden cohort used for final performance assessment

### Data Acquisition

The dataset consists of a retrospective, multi-institutional cohort of 457 pediatric patientswith high-grade glioma, imaged as part of routine clinical care. Conventional multiparametric MRI (mpMRI) sequences are included: pre-contrast T1-weighted (T1), post-contrast T1-weighted (T1CE), T2-weighted (T2), and T2-weighted fluid-attenuated inversion recovery (T2-FLAIR). These sequences represent the standard clinical protocol for pediatric brain tumor evaluation.

MRI data were acquired on scanners from multiple vendors at varying field strengths (1.5T and 3T), with heterogeneous acquisition protocols. Image acquisition parameters, including repetition time (TR), echo time (TE), slice thickness, field of view (FOV), and matrix size, have varying values across different participating institutions. Contrast-enhanced studies were performed following gadolinium administration, though timing post-contrast was not standardized. Head coils were used for all acquisitions. This heterogeneity reflects real-world clinical variability but may introduce challenges for direct cross-institutional comparisons.

**Clinical Data** Supporting clinical information has been extracted from electronic health records or the CBTN clinical data manifest, including patient demographics (e.g., age, sex), diagnostic subtype, and treatment-naïve status. These data elements were curated into a structured format for research use.

**Other Supporting Data** Expert-derived tumor segmentations of tumor subregions are included. Genomic data are not included in this release but can be accessed through companion datasets in external repositories, such as the CBTN, using provided linking identifiers. Imaging acquisition parameters are provided.

**Missing Data** Clinical and imaging acquisition metadata were incomplete in some cases, reflecting differences in documentation practices across institutions.

### Data Analysis

**File Format Conversions** Original MRI scans were converted from DICOM to NIfTI format using the publicly available BraTS Pipeline, implemented within the Cancer Imaging Phenomics Toolkit (CaPTk; [https://cbica.github.io/CaPTk/](https://cbica.github.io/CaPTk/)) and the Federated Tumor Segmentation (FeTS) tool ( [https://github.com/FETS-AI/Front-End/](https://github.com/FETS-AI/Front-End/)). During this step, all protected health information (PHI) was removed from DICOM headers to ensure compliance with de-identification standards.

**Image Preprocessing Steps** Following conversion, scans underwent pediatric-specific **defacing** using an automated pipeline ( [https://github.com/d3b-center/peds-auto-defacing-public](https://github.com/d3b-center/peds-auto-defacing-public)) to protect facial identity. Standardized preprocessing within the BraTS framework included intensity normalization and co-registration across MRI modalities.

**Manual Annotation and Segmentation Protocols** Initial tumor subregion segmentations were generated using a dedicated pediatric auto-segmentation method ( [https://github.com/d3b-center/peds-brain-seg-pipeline-public/](https://github.com/d3b-center/peds-brain-seg-pipeline-public/)). These preliminary labels followed the RAPNO (Response Assessment in Pediatric Neuro-Oncology) recommendations for pediatric high-grade gliomas and DIPGs and comprised four subregions:

1. **Enhancing Tumor (ET):** Areas showing contrast enhancement on T1CE relative to T1.
2. **Non-Enhancing Tumor (NET):** Abnormal signal intensity within the tumor not classified as ET or cystic, typically visible across T1, T2, or FLAIR without enhancement.
3. **Cystic Component (CC):** Fluid-filled tumor regions, hyperintense on T2 and hypointense on T1CE, with intensity comparable to cerebrospinal fluid.
4. **Peritumoral Edema (ED):** Hyperintense signal on FLAIR scans, appearing as finger-like spread that preserves underlying brain structure.

The automatically generated subregion labels were then manually revised using ITK-SNAP by volunteer neuroradiologists of varying levels of training. Annotators were provided with the four core mpMRI sequences (T1, T1CE, T2, FLAIR) and the fused automated segmentation as a starting point.

**Quality Control and Validation** Refined segmentations underwent iterative review by board-certified attending neuroradiologists. Segmentations deemed inaccurate were returned to annotators for further refinement until consensus was achieved. This multi-step review ensured high-quality annotations consistent with pediatric neuro-oncology standards.

**Automated Image Analyses** Beyond segmentation, no additional automated image-derived features (e.g., radiomic signatures) were released with this dataset. However, the provided preprocessing and segmentation pipelines enable reproducibility and can be adapted by researchers for feature extraction and downstream modeling. To maximize usability, particularly for deep learning applications, the released images are not skull-stripped (only defaced for de-identification). For researchers who require skull-stripped images, we also provide a pediatric-specific skull-stripping model available at: [https://github.com/d3b-center/peds-brain-auto-skull-strip](https://github.com/d3b-center/peds-brain-auto-skull-strip).

**Scripts, Code, and Software Versions** All preprocessing and annotation tools were implemented using open-source software:

- **CaPTk (v.1.9.1+)** for BraTS-standard preprocessing
- **FeTS tool** for federated segmentation pipeline execution
- **Pediatric auto-defacing tool** for identity protection
- **Pediatric segmentation pipeline** for initial tumor subregion labels
- **ITK-SNAP (v.3.8+)** for manual annotation refinement

### [Usage Notes](https://www.cancerimagingarchive.net/collection/brats-peds/\#)

**Data Organization and Naming Conventions** The dataset is organized by subject, with each subject assigned a unique identifier. Files are grouped in subject-specific directories and follow a standardized naming convention. For example:

BraTS-PED-00XXX-000/BraTS-PED-00XXX-000-t1n.nii.gz

BraTS-PED-00XXX-000/BraTS-PED-00XXX-000-t1c.nii.gz

BraTS-PED-00XXX-000/BraTS-PED-00XXX-000-t2w.nii.gz

BraTS-PED-00XXX-000/BraTS-PED-00XXX-000-t2f.nii.gz

BraTS-PED-00XXX-000/BraTS-PED-00XXX-000-seg.nii.gz

Naming elements are defined as follows:

- **BraTS:** Collection name (Brain Tumor Segmentation Challenge)
- **PED:** Pediatric subset designation
- **00XXX:** Subject identifier
- **000:** Timepoint identifier (currently only baseline imaging is included)
- **t1n, t1c, t2w, t2f:** Imaging sequence (native T1, contrast-enhanced T1, T2-weighted, T2-FLAIR, respectively)
- **seg:** Expert-refined tumor segmentation mask

**Training/Test Groupings** The dataset is formally split into training, validation, and testing subsets for the _BraTS-PEDs_ challenge.

- The training and validation cohorts include mpMRI scans and their associated expert-refined segmentation labels, enabling participants to train and calibrate their algorithms.
- The testing cohort is reserved for final performance assessment and can be requested from TCIA.

**File Formats and Software** All imaging and segmentation data are distributed in NIfTI-1 (.nii.gz) format, widely supported by open-source neuroimaging software including ITK-SNAP, 3D Slicer, and FSL, and Python programming language. Spreadsheet metadata (when provided) are distributed in CSV format, which can be opened in Excel, R, or Python.

**Potential Sources of Error or Variation**

Imaging protocols vary across contributing institutions, resulting in heterogeneity in acquisition parameters such as repetition time (TR), echo time (TE), slice thickness, and field strength. Although rigorous quality control procedures were applied, a small subset of scans may contain motion-related or acquisition artifacts that could influence downstream algorithm performance. Tumor segmentations were generated and refined through expert review by board-certified neuroradiologists, and approved by experienced pediatric neuro-radiologists. However, as with all manual or semi-manual annotations, some degree of inter- and intra-observer variability remains unavoidable.

In addition, a limited number of cases (n = 4) were identified with the following issues:

|     |     |
| --- | --- |
| BraTS-PED-00024-000 (Training Set) | Skull-stripped images |
| BraTS-PED-00098-000 (Training Set) | t1c image is skull-stripped |
| BraTS-PED-00281-000 (Validation Set) | Different orientation |
| BraTS-PED-00287-000 (Validation Set) | Head Tilt |

## Data Access

### Version 1: Updated 2025/12/19

| Title | Data Type | Format | Access Points | Subjects | Studies | Series | Images | License | Metadata |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Images (Training and Validation) | MR, Segmentation | NIfTI | [Download (32.7gb)](https://faspex.cancerimagingarchive.net/?context=eyJyZXNvdXJjZSI6InBhY2thZ2VzIiwidHlwZSI6ImV4dGVybmFsX2Rvd25sb2FkX3BhY2thZ2UiLCJpZCI6IjEyMTciLCJwYXNzY29kZSI6IjcxNmYxMzczYWQxMzZmZjhjZDI3YmI5ODIxMDc1MGJhMTFlZDA5YTEiLCJwYWNrYWdlX2lkIjoiMTIxNyIsImVtYWlsIjoiaGVscEBjYW5jZXJpbWFnaW5nYXJjaGl2ZS5uZXQifQ==)<br>Download requires [IBM-Aspera-Connect plugin](https://www.ibm.com/products/aspera/downloads#Client-deployed+software) | 348 |  |  | 1,649 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | — |
| Imaging Metadata | Other | TSV | [Download (58kb)](https://www.cancerimagingarchive.net/wp-content/uploads/BraTS-PEDs_Imaging_Info.tsv) | 112 |  |  |  | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | [View](https://www.cancerimagingarchive.net/wp-content/uploads/BraTS-PEDs_Imaging_Info_glossary.tsv) |
| Challenge metadata (Training, Validation, Test) | Demographic, Other | TSV | [Download (30kb)](https://www.cancerimagingarchive.net/wp-content/uploads/BraTS-PEDs_metadata.tsv) | 457 |  |  |  | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | [View](https://www.cancerimagingarchive.net/wp-content/uploads/BraTS-PEDs_metadata_glossary.tsv) |

Related Datasets

No related Analysis Results found: [Submit your proposal!](https://www.cancerimagingarchive.net/analysis-results/) [DFCI-BCH-BWH-PEDs-HGG](https://www.cancerimagingarchive.net/collection/dfci-bch-bwh-peds-hgg/)

Legend: Analysis Results\| Collections

## External Resources

The following external resources have been made available by the data submitters. These are not hosted or supported by TCIA, but may be useful to researchers utilizing this collection.

- **BraTS 2024 Challenge (MICCAI):** The dataset was included in the _BraTS 2024_ challenge and remains openly accessible through Synapse ID: syn53708249 ( [https://www.synapse.org/#!Synapse:syn53708249/wiki/](https://www.synapse.org/#!Synapse:syn53708249/wiki/)). This resource provides training, validation, and challenge-related documentation.
- **BraTS Lighthouse 2025 Challenge (MICCAI):** The dataset is also included in the _BraTS Lighthouse 2025_ Challenge, available via Synapse ID: syn64153130 ( [https://www.synapse.org/Synapse:syn64153130/](https://www.synapse.org/Synapse:syn64153130/wiki/631455)). This platform will serve as the primary hub for challenge benchmarking and evaluation in 2025.
- **CBTN (Children’s Brain Tumor Network):** Portions of the imaging data (without segmentation labels) can also be accessed directly from the CBTN data portal ( [https://cbtn.org/](https://cbtn.org/)), enabling linkage with complementary genomic and clinical data.
- **NCI Cancer Data Commons (Datacommons):** Additional subsets of the imaging data (no segmentation labels) are hosted on the NCI Cancer Data Commons ( [https://dataservice.datacommons.cancer.gov](https://dataservice.datacommons.cancer.gov/)), ensuring long-term availability within NCI-supported infrastructure.
- **Source Code and Tools:** Companion preprocessing and segmentation pipelines used in preparing the dataset are openly available on GitHub, including:

  - BraTS Pipeline via CaPTk ( [https://cbica.github.io/CaPTk/](https://cbica.github.io/CaPTk/))
  - Pediatric-specific defacing tool ( [https://github.com/d3b-center/peds-auto-defacing-public](https://github.com/d3b-center/peds-auto-defacing-public))
  - Pediatric segmentation pipeline ( [https://github.com/d3b-center/peds-brain-seg-pipeline-public/](https://github.com/d3b-center/peds-brain-seg-pipeline-public/))

## Citations & Data Usage Policy

**Data Citation Required:** Users must abide by the [TCIA Data Usage Policy and Restrictions](https://www.cancerimagingarchive.net/data-usage-policies-and-restrictions/). Attribution must include the following citation, including the Digital Object Identifier:

|     |     |
| --- | --- |
|  | #### Data Citation |
|  | Fathi Kazerooni, A., Khalili, N., Liu, X., Jiang, Z., Gandhi, D., Pavaine, J., Shah, L. M., Jones, B. V., Sheth, N., Prabhu, S. P., McAllister, A. S., Tu, W., Nandolia, K. K., Rodriguez, A., Shaikh, I. S., Sanchez-Montano, M., Lai, H. A., Haldar, D., Anderson, H., Bagheri, S., Zapaishchykova, A., Familiar, A.M., Gottipati, A., Haldar, S., Khalili, N., Maleki, N., Poussaint, T., Storm, P.B., Bornhorst, M., Packer, R., Hummel, T., de Blank, P., Hoffman, L., Aboian, M., Nabavizadeh, A., Ware, J.B., Kann, B.H., Bakas, S., Rood, B., Resnick, A., Vossough, A., Linguraru, M. G. (2025). _The Brain Tumor Segmentation in Pediatric Magnetic Resonance Imaging (BraTS-PEDs)_ (Version 1) \[Data set\]. The Cancer Imaging Archive. https://doi.org/10.7937/DX5C-TJ86 |

### [Detailed Description](https://www.cancerimagingarchive.net/collection/brats-peds/\#)

## Introduction

Pediatric brain tumors are the most common solid tumors in children and remain a leading cause of cancer-related mortality in the pediatric population. Accurate and reproducible tumor segmentation is critical for their characterization, guiding diagnosis, prognostication, and assessment of treatment response. Yet, only a limited number of automated segmentation methods have been specifically developed for pediatric brain tumors. Existing approaches have largely focused on delineating the T2-FLAIR hyperintense abnormality, commonly referred to as the whole tumor, without accounting for more detailed tumor subregions.

Over the past decade, the MICCAI Brain Tumor Segmentation ( _BraTS_) challenges have created a widely adopted benchmarking environment for adult gliomas, catalyzing the development and validation of advanced segmentation algorithms. However, comparable high-quality resources for pediatric populations have been lacking. To address this gap, the _BraTS-PEDs_ dataset introduces a dedicated pediatric neuro-oncology resource that leverages four routine MRI sequences, pre-contrast T1, post-contrast T1 (T1CE), T2, and T2-FLAIR, and provides expert-refined annotations of both whole tumor and relevant tumor subregions.

This dataset is unique in offering one of the first large-scale, multi-institutional, and standardized pediatric resources. The data is sourced from Children’s Brain Tumor Network (CBTN, [https://cbtn.org/](https://cbtn.org/)), DMG/DIPG Registry ( [https://dipgregistry.org/](https://dipgregistry.org/)), TCIA’s DFCI-BCH-BWH-PEDs-HGG Dataset (Boston Children’s Hospital) ( [https://www.cancerimagingarchive.net/collection/dfci-bch-bwh-peds-hgg/](https://www.cancerimagingarchive.net/collection/dfci-bch-bwh-peds-hgg/)), Duke University, Yale University. By publishing this dataset, we aim to promote innovation in algorithm development tailored to children, support the training of neuroradiologists in consistent tumor delineation, and enable outcome prediction. _BraTS-PEDs_ can serve as a benchmark reference that will accelerate translational research and improve clinical decision-making for pediatric brain tumors.

## Methods

### Subject Inclusion and Exclusion Criteria

The _BraTS-PEDs_ dataset includes pediatric subjects with histologically confirmed high-grade gliomas, encompassing high-grade astrocytomas and diffuse midline gliomas (DMGs). Within this group, both radiologically and histologically confirmed cases of diffuse intrinsic pontine glioma (DIPG) are represented. To ensure consistency, inclusion required the availability of all four conventional structural MRI sequences, i.e., T1, T1CE, T2, and T2-FLAIR, acquired at the treatment-naïve baseline imaging session, prior to surgery, radiation, or chemotherapy.

Exclusion criteria included imaging studies of insufficient quality for reliable tumor segmentation, such as those with significant motion or acquisition artifacts, as well as subjects younger than one month of age.

The dataset reflects a real-world pediatric high-grade glioma population by incorporating cases from multiple international institutions and consortia, thereby capturing the diversity of patient demographics, tumor locations, and clinical presentations observed in practice. However, several potential sources of bias should be noted. First, the dataset is overrepresented by cases from U.S. institutions and currently does not include international data, which may limit the diversity of imaging protocols and patient demographics. Second, there is a relative enrichment of DIPG cases due to their prevalence in pediatric trials, and a focus on treatment-naïve baseline imaging, which may underrepresent longitudinal treatment effects.

The dataset includes 457 pediatric patients with high-grade gliomas divided into:

- Training (n=257): mpMRI scans with expert-validated segmentation masks
- Validation (n=91): mpMRI scans without labels (used for leaderboard evaluation)
- Testing (n=109): Hidden cohort used for final performance assessment

### Data Acquisition

The dataset consists of a retrospective, multi-institutional cohort of 457 pediatric patientswith high-grade glioma, imaged as part of routine clinical care. Conventional multiparametric MRI (mpMRI) sequences are included: pre-contrast T1-weighted (T1), post-contrast T1-weighted (T1CE), T2-weighted (T2), and T2-weighted fluid-attenuated inversion recovery (T2-FLAIR). These sequences represent the standard clinical protocol for pediatric brain tumor evaluation.

MRI data were acquired on scanners from multiple vendors at varying field strengths (1.5T and 3T), with heterogeneous acquisition protocols. Image acquisition parameters, including repetition time (TR), echo time (TE), slice thickness, field of view (FOV), and matrix size, have varying values across different participating institutions. Contrast-enhanced studies were performed following gadolinium administration, though timing post-contrast was not standardized. Head coils were used for all acquisitions. This heterogeneity reflects real-world clinical variability but may introduce challenges for direct cross-institutional comparisons.

**Clinical Data** Supporting clinical information has been extracted from electronic health records or the CBTN clinical data manifest, including patient demographics (e.g., age, sex), diagnostic subtype, and treatment-naïve status. These data elements were curated into a structured format for research use.

**Other Supporting Data** Expert-derived tumor segmentations of tumor subregions are included. Genomic data are not included in this release but can be accessed through companion datasets in external repositories, such as the CBTN, using provided linking identifiers. Imaging acquisition parameters are provided.

**Missing Data** Clinical and imaging acquisition metadata were incomplete in some cases, reflecting differences in documentation practices across institutions.

### Data Analysis

**File Format Conversions** Original MRI scans were converted from DICOM to NIfTI format using the publicly available BraTS Pipeline, implemented within the Cancer Imaging Phenomics Toolkit (CaPTk; [https://cbica.github.io/CaPTk/](https://cbica.github.io/CaPTk/)) and the Federated Tumor Segmentation (FeTS) tool ( [https://github.com/FETS-AI/Front-End/](https://github.com/FETS-AI/Front-End/)). During this step, all protected health information (PHI) was removed from DICOM headers to ensure compliance with de-identification standards.

**Image Preprocessing Steps** Following conversion, scans underwent pediatric-specific **defacing** using an automated pipeline ( [https://github.com/d3b-center/peds-auto-defacing-public](https://github.com/d3b-center/peds-auto-defacing-public)) to protect facial identity. Standardized preprocessing within the BraTS framework included intensity normalization and co-registration across MRI modalities.

**Manual Annotation and Segmentation Protocols** Initial tumor subregion segmentations were generated using a dedicated pediatric auto-segmentation method ( [https://github.com/d3b-center/peds-brain-seg-pipeline-public/](https://github.com/d3b-center/peds-brain-seg-pipeline-public/)). These preliminary labels followed the RAPNO (Response Assessment in Pediatric Neuro-Oncology) recommendations for pediatric high-grade gliomas and DIPGs and comprised four subregions:

1. **Enhancing Tumor (ET):** Areas showing contrast enhancement on T1CE relative to T1.
2. **Non-Enhancing Tumor (NET):** Abnormal signal intensity within the tumor not classified as ET or cystic, typically visible across T1, T2, or FLAIR without enhancement.
3. **Cystic Component (CC):** Fluid-filled tumor regions, hyperintense on T2 and hypointense on T1CE, with intensity comparable to cerebrospinal fluid.
4. **Peritumoral Edema (ED):** Hyperintense signal on FLAIR scans, appearing as finger-like spread that preserves underlying brain structure.

The automatically generated subregion labels were then manually revised using ITK-SNAP by volunteer neuroradiologists of varying levels of training. Annotators were provided with the four core mpMRI sequences (T1, T1CE, T2, FLAIR) and the fused automated segmentation as a starting point.

**Quality Control and Validation** Refined segmentations underwent iterative review by board-certified attending neuroradiologists. Segmentations deemed inaccurate were returned to annotators for further refinement until consensus was achieved. This multi-step review ensured high-quality annotations consistent with pediatric neuro-oncology standards.

**Automated Image Analyses** Beyond segmentation, no additional automated image-derived features (e.g., radiomic signatures) were released with this dataset. However, the provided preprocessing and segmentation pipelines enable reproducibility and can be adapted by researchers for feature extraction and downstream modeling. To maximize usability, particularly for deep learning applications, the released images are not skull-stripped (only defaced for de-identification). For researchers who require skull-stripped images, we also provide a pediatric-specific skull-stripping model available at: [https://github.com/d3b-center/peds-brain-auto-skull-strip](https://github.com/d3b-center/peds-brain-auto-skull-strip).

**Scripts, Code, and Software Versions** All preprocessing and annotation tools were implemented using open-source software:

- **CaPTk (v.1.9.1+)** for BraTS-standard preprocessing
- **FeTS tool** for federated segmentation pipeline execution
- **Pediatric auto-defacing tool** for identity protection
- **Pediatric segmentation pipeline** for initial tumor subregion labels
- **ITK-SNAP (v.3.8+)** for manual annotation refinement

### [Usage Notes](https://www.cancerimagingarchive.net/collection/brats-peds/\#)

**Data Organization and Naming Conventions** The dataset is organized by subject, with each subject assigned a unique identifier. Files are grouped in subject-specific directories and follow a standardized naming convention. For example:

BraTS-PED-00XXX-000/BraTS-PED-00XXX-000-t1n.nii.gz

BraTS-PED-00XXX-000/BraTS-PED-00XXX-000-t1c.nii.gz

BraTS-PED-00XXX-000/BraTS-PED-00XXX-000-t2w.nii.gz

BraTS-PED-00XXX-000/BraTS-PED-00XXX-000-t2f.nii.gz

BraTS-PED-00XXX-000/BraTS-PED-00XXX-000-seg.nii.gz

Naming elements are defined as follows:

- **BraTS:** Collection name (Brain Tumor Segmentation Challenge)
- **PED:** Pediatric subset designation
- **00XXX:** Subject identifier
- **000:** Timepoint identifier (currently only baseline imaging is included)
- **t1n, t1c, t2w, t2f:** Imaging sequence (native T1, contrast-enhanced T1, T2-weighted, T2-FLAIR, respectively)
- **seg:** Expert-refined tumor segmentation mask

**Training/Test Groupings** The dataset is formally split into training, validation, and testing subsets for the _BraTS-PEDs_ challenge.

- The training and validation cohorts include mpMRI scans and their associated expert-refined segmentation labels, enabling participants to train and calibrate their algorithms.
- The testing cohort is reserved for final performance assessment and can be requested from TCIA.

**File Formats and Software** All imaging and segmentation data are distributed in NIfTI-1 (.nii.gz) format, widely supported by open-source neuroimaging software including ITK-SNAP, 3D Slicer, and FSL, and Python programming language. Spreadsheet metadata (when provided) are distributed in CSV format, which can be opened in Excel, R, or Python.

**Potential Sources of Error or Variation**

Imaging protocols vary across contributing institutions, resulting in heterogeneity in acquisition parameters such as repetition time (TR), echo time (TE), slice thickness, and field strength. Although rigorous quality control procedures were applied, a small subset of scans may contain motion-related or acquisition artifacts that could influence downstream algorithm performance. Tumor segmentations were generated and refined through expert review by board-certified neuroradiologists, and approved by experienced pediatric neuro-radiologists. However, as with all manual or semi-manual annotations, some degree of inter- and intra-observer variability remains unavoidable.

In addition, a limited number of cases (n = 4) were identified with the following issues:

|     |     |
| --- | --- |
| BraTS-PED-00024-000 (Training Set) | Skull-stripped images |
| BraTS-PED-00098-000 (Training Set) | t1c image is skull-stripped |
| BraTS-PED-00281-000 (Validation Set) | Different orientation |
| BraTS-PED-00287-000 (Validation Set) | Head Tilt |

### [Acknowledgements](https://www.cancerimagingarchive.net/collection/brats-peds/\#)

Success of any challenge in the medical domain depends upon the quality of well annotated multi-institutional datasets. We are grateful to all the data contributors, annotators, and approvers for their time and efforts. Our profound thanks go to the Children’s Brain Tumor Network (CBTN), the Collaborative Network for Neuro-oncology Clinical Trials (CONNECT), the International DIPG/DMG Registry (DIPGR), the American Society of Neuroradiology (ASNR), and the Medical Image Computing and Computer Assisted Intervention (MICCAI) Society for their invaluable support of this challenge.

### [Funding Sources](https://www.cancerimagingarchive.net/collection/brats-peds/\#)

Research reported in this publication was partly supported by the National Institutes of Health (NIH) under award numbers: NCI/ITCR:U01CA242871 and NCI:UH3CA236536, and by grant funding from the Pediatric Brain Tumor Foundation and DIPG/DMG Research Funding Alliance (DDRFA).

### [Related Publications](https://www.cancerimagingarchive.net/collection/brats-peds/\#)

## Publications by the Dataset Authors

The authors recommended the following as the best source of additional information about this dataset:

|     |     |
| --- | --- |
|  | #### Publication Citation |
|  | Fathi Kazerooni, A., Khalili, N., Liu, X., Haldar, D., Jiang, Z., Zapaishchykova, A., Pavaine, J., Shah, L. M., Jones, B. V., Sheth, N., Prabhu, S. P., McAllister, A. S., Tu, W., Nandolia, K. K., Rodriguez, A. F., Shaikh, I. S., Sanchez-Montano, M., Lai, H. A., Adewole, M., … Linguraru, M. G. (2025). **BraTS-PEDs: Results of the Multi-Consortium International Pediatric Brain Tumor Segmentation Challenge 2023.** Machine Learning for Biomedical Imaging, 3(June 2025), 72–87. [https://doi.org/10.59275/j.melba.2025-f6fg](https://doi.org/10.59275/j.melba.2025-f6fg) |

|     |     |
| --- | --- |
|  | #### Publication Citation |
|  | Fathi Kazerooni, A., Khalili, N., Liu, X., Haldar, D., Jiang, Z., Anwar, S. M., Albrecht, J., Adewole, M., Anazodo, U., Anderson, H., Bagheri, S., Baid, U., Bergquist, T., Borja, A. J., Calabrese, E., Chung, V., Conte, G.-M., Dako, F., Eddy, J., … Linguraru, M. G. (2023). **The Brain Tumor Segmentation (BraTS) Challenge 2023: Focus on Pediatrics (CBTN-CONNECT-DIPGR-ASNR-MICCAI BraTS-PEDs) (Version 7)**. arXiv. [https://doi.org/10.48550/ARXIV.2305.17033](https://doi.org/10.48550/ARXIV.2305.17033) |

|     |     |
| --- | --- |
|  | #### Publication Citation |
|  | Kazerooni, A. F., Khalili, N., Liu, X., Gandhi, D., Jiang, Z., Anwar, S. M., Albrecht, J., Adewole, M., Anazodo, U., Anderson, H., Baid, U., Bergquist, T., Borja, A. J., Calabrese, E., Chung, V., Conte, G.-M., Dako, F., Eddy, J., Ezhov, I., … Linguraru, M. G. (2024). **The Brain Tumor Segmentation in Pediatrics (BraTS-PEDs) Challenge: Focus on Pediatrics (CBTN-CONNECT-DIPGR-ASNR-MICCAI BraTS-PEDs) (Version 4)**. arXiv. [https://doi.org/10.48550/ARXIV.2404.15009](https://doi.org/10.48550/ARXIV.2404.15009) |

|     |     |
| --- | --- |
|  | #### Publication Citation |
|  | Fathi Kazerooni, A., Khalili, N., Liu, X., Haldar, D., Jiang, Z., Zapaishchykova, A., Pavaine, J., Shah, L. M., Jones, B. V., Sheth, N., Prabhu, S. P., McAllister, A. S., Tu, W., Nandolia, K. K., Rodriguez, A. F., Shaikh, I. S., Sanchez-Montano, M., Lai, H. A., Adewole, M., … Linguraru, M. G. (2025). **BraTS-PEDs: Results of the Multi-Consortium International Pediatric Brain Tumor Segmentation Challenge 2023.** Machine Learning for Biomedical Imaging, 3(June 2025), 72–87. [https://doi.org/10.59275/j.melba.2025-f6fg](https://doi.org/10.59275/j.melba.2025-f6fg) |

|     |     |
| --- | --- |
|  | #### Publication Citation |
|  | Fathi Kazerooni, A., Khalili, N., Liu, X., Haldar, D., Jiang, Z., Anwar, S. M., Albrecht, J., Adewole, M., Anazodo, U., Anderson, H., Bagheri, S., Baid, U., Bergquist, T., Borja, A. J., Calabrese, E., Chung, V., Conte, G.-M., Dako, F., Eddy, J., … Linguraru, M. G. (2023). **The Brain Tumor Segmentation (BraTS) Challenge 2023: Focus on Pediatrics (CBTN-CONNECT-DIPGR-ASNR-MICCAI BraTS-PEDs) (Version 7)**. arXiv. [https://doi.org/10.48550/ARXIV.2305.17033](https://doi.org/10.48550/ARXIV.2305.17033) |

|     |     |
| --- | --- |
|  | #### Publication Citation |
|  | Kazerooni, A. F., Khalili, N., Liu, X., Gandhi, D., Jiang, Z., Anwar, S. M., Albrecht, J., Adewole, M., Anazodo, U., Anderson, H., Baid, U., Bergquist, T., Borja, A. J., Calabrese, E., Chung, V., Conte, G.-M., Dako, F., Eddy, J., Ezhov, I., … Linguraru, M. G. (2024). **The Brain Tumor Segmentation in Pediatrics (BraTS-PEDs) Challenge: Focus on Pediatrics (CBTN-CONNECT-DIPGR-ASNR-MICCAI BraTS-PEDs) (Version 4)**. arXiv. [https://doi.org/10.48550/ARXIV.2404.15009](https://doi.org/10.48550/ARXIV.2404.15009) |

## Research Community Publications

TCIA maintains a [list of publications](https://commons.datacite.org/doi.org/10.7937/dx5c-tj86) that leveraged this dataset. If you have a manuscript you’d like to add please [contact TCIA’s Helpdesk](http://www.cancerimagingarchive.net/support/).

TCIA maintains a [list of publications](https://commons.datacite.org/doi.org/10.7937/dx5c-tj86) that leveraged this dataset. If you have a manuscript you’d like to add please [contact TCIA’s Helpdesk](http://www.cancerimagingarchive.net/support/).

### [Additional Publications Related to this Work](https://www.cancerimagingarchive.net/collection/brats-peds/\#)

×

## You are leaving TCIA

TCIA partners with [NCI's Cancer Research Data Commons](https://datacommons.cancer.gov/) for enhanced access to many datasets. Questions? Contact our [Helpdesk](https://www.cancerimagingarchive.net/support).

Close [Proceed](https://www.cancerimagingarchive.net/collection/brats-peds/#)

[Share](https://www.cancerimagingarchive.net/collection/brats-peds/#)

[Share](https://www.cancerimagingarchive.net/collection/brats-peds/# "Share this") [Share](https://www.cancerimagingarchive.net/collection/brats-peds/# "Share this") [Share](https://www.cancerimagingarchive.net/collection/brats-peds/# "Share this") [Pin](https://www.cancerimagingarchive.net/collection/brats-peds/# "Pin this")

© 2026 The Cancer Imaging Archive (TCIA). [TCIA Site License](https://creativecommons.org/licenses/by/3.0/). [Data Usage License & Citation Requirements](https://www.cancerimagingarchive.net/data-usage-policies-and-restrictions/).

TCIA ISSN: [2474-4638](https://portal.issn.org/resource/ISSN/2474-4638#)

[Back to top](https://www.cancerimagingarchive.net/collection/brats-peds/#)

- [vimeo](https://vimeo.com/thecancerimagingarchive)
- [email](https://groups.google.com/forum/#!forum/tcia-announcements)

[Close Menu](https://www.cancerimagingarchive.net/collection/brats-peds/#)