#import "@preview/merman:0.1.0": mermaid
#set page(margin: 1.75in)
#set par(leading: 0.55em, spacing: 0.55em, first-line-indent: 1.8em, justify: true)
#set text(font: "New Computer Modern")
// #show raw: set text(font: "New Computer Modern Mono")
#show math.equation: set text(weight: "regular")
#show heading: set block(above: 1.4em, below: 1em)

#align(center)[
    #image("image.png", width: 30%)

    = Software Requirements Specification

    For

    #strong[
        ASTRONOMICAL IMAGE RECONSTRUCTION: DEPLOYING A PHYSICS-INFORMED DEEP
        LEARNING APPROACH TO PREDICT MISSING SPECTRAL BANDS
    ]\
    #strong[12-10-2026]

    Prepared by

    #figure(
        align(center)[
            #table(
                columns: (34.93%, 34.8%, 30.27%),
                align: (center, center, center),
                table.header(
                    table.cell(align: center)[*Specialization*],
                    table.cell(align: center)[*SAP ID*],
                    table.cell(align: center)[*Name*],
                ),
                [Data Science], [500124827], [Kshitij Chandrakar],
                [Data Science], [500122570], [Anchal Negi],
                [Data Science], [500121978], [Chirag Garg],
                [Data Science], [500124731], [Vedant Kedia],
                table.hline(),
            )
        ],
        kind: table,
    )

    School Of Computer Science

    UPES,

    Dehradun - 248007, Uttarakhand
]

// ============================================================
// Revision History
// ============================================================

#pagebreak()

#align(center)[
    = Revision History

    #figure(
        align(center)[
            #table(
                // columns: (11.77%, 36.82%, 26.21%, 25.2%),
                columns: 4,
                align: (left, left, left, left),
                table.header(
                    table.cell(align: left)[*Date*],
                    table.cell(align: left)[*Change*],
                    table.cell(align: left)[*Reason for Changes*],
                    table.cell(align: left)[*Mentor Signature*],
                ),
                table.hline(),
                [12-10-2026], [Initial SRS], [], [],
            )
        ],
        kind: table,
    )
]


#pagebreak()


#outline()



#set par(
    justify: true,
)
#set heading(numbering: "1.")

#pagebreak()

#include "synopsis.typ"
#pagebreak()
#set heading(offset: 1)
= Software Requirements Specification
#include "srs.typ"


#bibliography("Bibliography.bib", full: true)
