
#import "@preview/merman:0.1.0": show-mermaid-blocks

#show raw.where(lang: "mermaid"): show-mermaid-blocks(width: 100%)

= Problem Statement



// Multi-band astronomical datasets are rarely complete in practice. Instrumental
// limitations, scheduling constraints, atmospheric interference and gaps in survey
// coverage all contribute to some bands being missing for a subset of observed
// objects.

Different telescopes across the world uses different set of sensors to collect
the data in a fixed wavelength of the electromagnetic spectrum. The collected
images are therefore too few and infrequent for most galaxies, leading to
sparsely imaged galaxies across different wavelengths. This makes the study of
galaxies and their physical properties very limiting due to lack of data in
crucial frequencies. Our goal is to bridge this gap by making physics informed
estimates of the expected flux coming out of a galaxy in different bands and
create a reconstructed image even when some bands are not present in the
original observation.

= Abstract
The study of the physical nature of galaxies involves their images in different visible bands. However, with SOTA telescopes deployed to image these galaxies in multiple bands, there are still a lot of bands missing from these images. This makes the physical nature of the galaxies unknown. The proposed model will learn the physical rules between these different observed wavelengths and help us make a educated guess about the bands that it has not been observed in yet.This will help us understand the unobserved underlying physics of the galaxies if they have been imaged by known bands. This should in-turn help the study of the galaxies and their properties to help cosmologists model the universe with more precision.

= Objectives

The specific objectives that this project is working towards are as follows:


- To find the mathematical relationships that exist between the observed bands
    and the missing target band.
- To embed the physical constraints into the Model's Loss Function To develop a
    physics-informed model capable of reconstructing a missing spectral band of
    an astronomical image.
- To validate the reconstructed images against the corresponding ground-truth
    observations that were held out during training.
-       To assess how well the trained model generalizes across different types
      of astronomical objects and imaging conditions present in the HSC
      dataset. ( Different Redshifts, galaxy shapes )

// - To develop a physics-informed neural network capable of reconstructing a
//     missing spectral
// band of an astronomical image.
// - To learn the non-linear spatial and spectral relationships that exist between
//     the observed
// bands and the missing target band.
// - To embed physical constraints — such as flux conservation and colour
//     (band-ratio)
// consistency — directly into the model's loss function, rather than relying
// purely on pixel- level error.
// - To validate the reconstructed images against the corresponding ground-truth
//     observations
// that were held out during training.
// - To evaluate the quality of the reconstruction using standard image-quality
//     metrics (MAE,
// PSNR, SSIM) as well as astronomically meaningful checks.
// - To benchmark the physics-informed model's performance against a standard
//     (non-physics-
// informed) deep learning baseline, in order to quantify the actual benefit of
// adding physical constraints.
// - To assess how well the trained model generalizes across different types of
//     astronomical
// objects and imaging conditions present in the SDSS dataset

= Introduction
Astronomical objects give off light across a very wide range of wavelengths, and
no single instrument can capture all of it. To get around this, large sky
surveys such as the Sloan Digital Sky Survey (SDSS) image the same patch of sky
through several optical filters, commonly referred to as the g, r, i, z, y
bands. Each of these bands is sensitive to a different part of the spectrum and
therefore reveals a different physical aspect of the object being studied —
bluer bands, for instance, are more responsive to young and hot stellar
populations, while redder bands carry more information about older stars and
interstellar dust. Studying an object across all these bands together is what
allows researchers to build a fuller picture of its properties, whether that is
galaxy morphology, star formation history, or dust content #figure(
    image("RealGalaxies.png", width: 80%),
    caption: [Data Samples from the survey. Notice the high amount of noise in
        the y band in sample 2 and 3, and in the g band in sample 3],
) <fig:real-galaxies>


#figure(
    image("BandCoverage.jpg"),
    caption: [Coverage of the spectrum by the source data survey, the instrument
        used was HSC],
)
Assuming a homogeneous universe, 90% of the objects observed via JWST in the
Infrared band would not be visible in the visible wavelengths, a similar
statisic would also be true for X-Rays and the Visible spectrum. This implies
that there is an inherent lack of data for the newly observed objects.
#figure(
    image("LossOfDataDueToFrequency.png"),
    caption: [Loss of data due to higher frequencies],
)


This project explores a third option — using a deep learning model to predict
the missing band directly from the bands that are already available. The idea
itself is not new; image-to-image translation using neural networks has been
applied to similar band-prediction problems before. What this project adds is a
physics-informed element: rather than letting the network learn a purely
data-driven mapping, physical constraints such as flux conservation and spectral
energy distribution (SED) consistency are built into the training process
itself. The intention is that the reconstructed band should not just look
visually plausible, but should also hold up when checked against the physics
that actually governs how light behaves across these bands. Once a band is
reconstructed, it will be compared against the real, observed version of that
band using standard image similarity metrics — Mean Absolute Error (MAE), Peak
Signal-to-Noise Ratio (PSNR).

== Relations between the Intrinsic and Observed Radiation
- Intrinsic radiation: radiation produced by the source before modification by
intervening dust.
- Observed radiation: radiation that reaches the observer after propagation
    through
the galaxy


The effect of interstellar dust does not depend only on the total amount of
dust. It also depends on where the dust is located relative to the stars. For
example:
- a young stellar region may be deeply embedded in a dusty cloud;
- another stellar region may have a relatively clear line of sight;
- dust may be distributed in lanes, clumps or diffuse structures across the
    galaxy.
Therefore, dust can affect not only the total flux of a galaxy but also its
apparent spatial structure in a particular band

Two important interactions between radiation and dust are absorption and
scattering
=== Absorption
In absorption, energy from an incoming photon is transferred to a dust grain. As
a result, that photon no longer contributes directly to the stellar radiation
travelling towards the observer. The absorbed energy contributes to heating the
dust. The heated dust can later emit radiation at longer wavelengths,
particularly in the in- frared. Therefore, dust does not simply destroy energy.
Instead, it changes how the energy is distributed across wavelength


#figure(image("Absorption.jpg"))

=== Scattering
Scattering differs from absorption because the photon is not necessarily
destroyed. Instead, its direction of propagation changes after interaction with
a dust grain. A photon originally travelling towards the telescope may be
redirected away from the observer. Conversely, photons travelling in other
directions may also be scattered into the line of sight. Thus, the net
observational effect depends on the geometry of the system as well as the
scattering properties of the dust.

#figure(image("Scattering.jpg"), caption: [

    The image above shows the expanding X-ray rings caused by interstellar dust
    scattering around the transient magnetar 1E 1547.0–5408. The apparent
    angular expansion of the three rings is due to the longer pathlength of the
    burst radiation scattered by three layers of dust along the line of sight.
])

=== Attenuation Information

The following information describes how attenuation interacts with the observed
flux.
$ F_(lambda, "obs") = F_(lambda, "int") 10^(0.4 A_lambda), $

- $F_(lambda, "obs")$ is the observed flux,
- $F_(lambda, "int")$ is the intrinsic flux before attenuation,
- $A_lambda$ is the attenuation at wavelength $lambda$, expressed in magnitudes.

Dust attenuation cannot be treated as a uniform multiplier that dims all five
images equally, because attenuation is wavelength dependent. If the attenuation
values in all bands were identical, the galaxy would simply appear fainter by
the same relative amount in every channel. However, since the attenuation
differs across bands, dust alters both the total brightness of the galaxy and
the relative brightness between the five bands—changing the observed colours and
spectral shape.
#figure(
    table(
        columns: (auto, auto, auto, auto),
        table.header(
            [*Band*],
            [*Rest* $lambda$],
            [*Relative Dust Sensitivity*],
            [*Interpretation*],
        ),
        table.hline(y: 1),
        [$g$],
        [158.5 nm],
        [Very high],
        [Shortest rest-frame wavelength in the set. A decrease in flux can be
            strongly influenced by UV attenuation.],
        [$r$],
        [205.8 nm],
        [High],
        [Still strongly within the UV. Useful for comparison with $g$ to study
            changes in the short-wavelength UV continuum.],
        [$i$],
        [257.0 nm],
        [High to moderate],
        [Provides an intermediate UV measurement and helps establish the
            wavelength dependence of the observed flux.],
        [$z$],
        [296.6 nm],
        [Moderate],
        [Longer UV wavelength; useful for comparison with the more strongly
            attenuated shorter-wavelength channels.],
        [$y$],
        [325.4 nm],
        [Relatively lower],
        [Longest rest-frame wavelength of the five, though still in the
            UV/near-UV and therefore not dust-free.],
        table.hline(y: 6),
    ),
    caption: [Qualitative interpretation of dust effects across the five bands
        at $z = 2$.],
)

=== Affect of the Dust on the Image
Dust can also affect different spatial regions of a galaxy differently. For
example, a dusty star-forming region may appear weak in a short-wavelength
channel even if intrinsically strong UV emission is being generated behind the
dust. Consequently, wavelength-dependent dust effects can modify
- total flux,
- colour,
- contrast,
- visibility of star-forming structures,
- apparent morphology across bands.
Therefore, when the same galaxy is compared across multiple bands, differences
in ap- pearance can contain both intrinsic stellar information and propagation
effects caused by dust


= Literature Review

A number of recent studies have looked at problems that are closely related to
this one, even if not identical in scope.


#table(
    columns: (auto, 1fr),
    inset: 10pt,
    align: (left + horizon, left + horizon),
    stroke: 0.5pt,

    [*Citation*], [*What they did*],

    [Zaazou, Bihlo and Tricco (2025)],
    [Translated galaxy images across ultraviolet, visible and infrared bands
        using generative deep learning, and showed that a network can learn a
        reasonably reliable mapping even between parts of the spectrum that are
        quite far apart from each other. This is encouraging for the present
        project, since the bands being worked with here (u, g, r, i, z) are all
        optical but still differ enough in the physics they capture.],

    [Chen et al. (2022)],
    [Writing in _Remote Sensing_, addressed the recovery of missing or
        incomplete time-series information in MODIS satellite data using
        deep-learning-based gap-filling methods. While the application is
        different, the underlying idea — using learned relationships to fill in
        data that was never observed — is directly relevant here.],

    [Wang et al. (2024)],
    [Published in _Sensors_, looked at the problem from a somewhat opposite
        angle: reconstructing detailed spectral information starting from
        ordinary RGB imagery. Their results suggest that cross-band
        relationships can be learned even when the input information is fairly
        limited, which is a useful reference point for how much can
        realistically be expected from a model trained on just three or four
        bands.],

    [Castagna et al. (2020)],
    [Demonstrated a related idea in the context of Landsat 8 imagery, retrieving
        an additional band useful for inland water-quality analysis — again
        reinforcing that band-reconstruction approaches have found genuine,
        practical use outside of astronomy as well.],
)
The dataset considered were the Sloan Digital Sky Survey (SDSS), and The Hyper
Suprime-Cam Subaru Strategic Program (HSC) for initial training.


= Methodologies

== Out-of-Scope

- The project will not involve the acquisition of new observational data. It
    will operate exclusively on existing, publicly available, or provided
    datasets.
- The system will not be designed as a real-time data processing pipeline for
    live telescope feeds.
- The project will not be responsible for the primary discovery of new physical
    laws or cosmological principles; its focus is on the application of existing
    principles for image reconstruction.
- Deployment and long-term maintenance of the final model in a production
    environment are outside the scope of this project phase.



== In-Scope

=== Completed So far
- Development of baseline models for performance benchmarking:
    - A naive scaling approach to test for a simple multiplicative relationship
        between bands.
    - A Pixelwise Linear Combination model (equivalent to a 1x1 convolution).

=== Future Implementation
- Implementation of a suite of intermediate models:
    - *B2:* A U-Net architecture.
    - *B3:* A U-Net architecture augmented with Feature-wise Linear Modulation
        (FiLM) and a Negative Log-Likelihood (NLL) loss function.
    - *P1–P3:* A series of models incorporating explicit physics-based
        constraints.
- Development of the final proposed model: A *PINN-based ViT* architecture.
- Creation of a robust data handling pipeline for ingesting, preprocessing, and
    augmenting astronomical image data.
- Design of a comprehensive evaluation framework to quantitatively and
    qualitatively assess the performance of all models.


== Implementations

=== Naive Scaling Approach

This is a non-neural "floor test" to determine if the yy-band is simply a scaled
copy of the z-band morphology using the following formula.

$ hat(y)(x, y) = z(x, y) times 10^(0.4 times Delta (z - y)_"median") $

where $Delta (z - y)_"median"$ is the median of
$(z_"cmodel_mag" - y_"cmodel_mag")$ computed strictly from valid galaxies in the
training set.

=== Pixelwise Linear Combination (1×1 Convolution)

Tests whether $y$-band prediction is purely a local spectral interpolation
across the 4 input bands, without any spatial or contextual reasoning.

It uses the following formula

$
    hat(y)(x, y) = w_g dot g(x, y) + w_r dot r(x, y) + w_i dot i(x, y) + w_z dot z(x, y) + b
$

==== Architecture

#figure(image("1x1Architecture.png"), caption: [architecture of the Linear
    Combination])

= Results

#figure(
    table(
        columns: 3,
        // align: center + horizon,
        // stroke: 0.5pt + black,

        // Header row
        table.header(
            [*Metric*], [*B0 (Copy-$z$)*], [*B1 (Linear $1 times 1$)*]
        ),

        // Params
        [Params], [0], [5],

        // Pixel-level metrics
        [Test MAE], [0.3505], [0.3276],
        [PSNR], [37.431], [37.991],
        [SSIM], [0.8694], [0.8785],

        // Photometric metrics
        [Flux NMAD], [0.0402], [0.0395],
        [$sigma ("mag")$], [0.0431], [0.0423],
        [Outlier %], [0.504], [1.217],
        [$sigma (z - y)$], [0.0431], [0.0423],
    ),
    caption: [Test-set comparison of Baseline B0 (Copy-$z$) and Baseline B1
        (Linear $1 times 1$).],
    kind: table,
) <tab:b0_vs_b1>
#figure(image("galaxy_grid.png"), caption: [prediction of the images according
    to each baseline model])

#pagebreak()
// == Where does B0 Fail
// #table(
//   columns: 8,
//   // align: (left, right, right, right, right, right, right, right, left),
//
//   table.header(
//     [*Z RANGE*], [*GALAXIES*], [*G->Y*], [*R->Y*], [*I->Y*], [*Z->Y*], [*PEARSON(Z,Y)*], [*ORDERING*]
//   ),
//
//   [0.00–0.20], [9,477],  [*-0.195*], [0.245], [0.199], [*0.523*], [0.9885], [z > r > i > g],
//   [0.20–0.40], [7,595],  [*-0.316*], [0.223], [0.332], [*0.469*], [0.9829], [z > i > r > g],
//   [0.40–0.60], [9,824],  [*-0.109*], [0.184], [0.291], [*0.432*], [0.9702], [z > i > r > g],
//   [0.60–0.80], [6,535],  [*-0.183*], [0.030], [0.235], [*0.703*], [0.9548], [z > i > r > g],
//   [0.80–1.00], [2,554],  [*-0.209*], [0.348], [0.177], [*0.468*], [0.9291], [z > r > i > g],
//   [1.00–1.25], [1,316],  [0.134],    [0.255], [0.183], [*0.365*], [0.9398], [z > r > i > g],
//   [1.25–1.50], [753],    [0.039],    [0.258], [0.202], [*0.366*], [0.9479], [z > r > i > g],
//   [1.50–2.00], [938],    [0.074],    [0.199], [0.209], [*0.445*], [0.9511], [z > i > r > g],
//   [2.00–4.00], [1,922],  [0.112],    [0.194], [*0.382*], [0.271], [0.9448], [i > z > r > g],
// )
