# Data sources and attribution

## Original benchmarks

- **PASTIS** by Vivien Sainte Fare Garnot and Loïc Landrieu. [Zenodo record and license](https://zenodo.org/records/5012942) · [Benchmark](https://github.com/VSainteuf/pastis-benchmark) · [Paper](https://doi.org/10.1109/ICCV48922.2021.00483).
- **MTLCC** by Marc Rußwurm and Marco Körner. [Zenodo record and terms](https://zenodo.org/records/5712933) · [Dataset code](https://github.com/MarcCoru/MTLCC) · [Paper](https://doi.org/10.3390/ijgi7040129).

The Zenodo records for PASTIS and MTLCC each list [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Download both archives directly from their maintainers. Their respective terms apply. No original benchmark archive is redistributed in this repository.

The implementation includes sample IDs and statistics for both benchmarks. The architecture illustration uses the PASTIS optical imagery and crop labels supplied by Sainte Fare Garnot and Landrieu. The model outputs are our own.

## French extension, crop years 2019–2024

**Contains modified Copernicus Sentinel data 2018–2024.** The ten study sites use Sentinel-2 L2A scenes indexed by [Element 84 Earth Search](https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a). Images were clipped, aligned on a 10 m grid, selected by acquisition date and packaged by crop year. See the [Copernicus Sentinel data notice](https://ewds.climate.copernicus.eu/licences/ec-sentinel).

**Label source:** Agence de services et de paiement (ASP), distributed by Institut national de l'information géographique et forestière (IGN), [Registre parcellaire graphique](https://www.data.gouv.fr/datasets/rpg), annual parcel layers for 2019, 2020, 2021, 2022, 2023 and 2024. The public dataset catalogue records an update on 29 September 2026. The annual data are available under [Licence Ouverte / Open Licence 2.0](https://www.data.gouv.fr/pages/legal/licences/etalab-2-0). Processed labels are derived from anonymized parcel geometry and crop codes, rasterized and harmonized to the evaluation classes. They are research labels, not an official map from ASP or IGN.

Preserve these credits and the applicable source terms when sharing any derived imagery or labels. The software license does not replace the terms governing the datasets. No original parcel files, landholder identifiers, credentials or private training records are included.

## Figures

Workflow and architecture examples use the above PASTIS, MTLCC and extension data. The location insets use [Natural Earth](https://www.naturalearthdata.com/). All examples are credited to their respective data providers.
