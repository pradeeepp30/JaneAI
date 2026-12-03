# JANE AI result screen prototypes

All three use the same photograph and mock findings so the design choices can be compared directly. The HTML files embed the image, typography, SVG assets, and interaction code. Each can be opened offline. Upload only previews a local image. The report and timeline contain mock data.

## A — Darkroom

Archivo Wide makes the verdict feel like a label printed at the lab. Schibsted Grotesk keeps the controls legible, and Martian Mono is reserved for scores, numbering and timing. Near-black and bone frame the print. Safelight red marks evidence in the loupe and the rubber stamp, while amber identifies the active layer. The print takes most of the available width. The evidence strip sits to its right on desktop and below it on mobile.

The loupe reveals the selected layer in place. It tracks the pointer, accepts taps, and moves by arrow key when focused. Replay development reveals the print in seven stages. With reduced motion, the status advances without animating the image.

## B — Riso Zine

Bricolage Grotesque gives the verdict distinctive forms that remain legible with a two-pixel offset. DM Sans handles instructions and labels, and Space Mono distinguishes numeric evidence. Blue is the text and control ink, pink encodes the halftone and underline, and yellow carries the evidence sheet. The left-hand headline and torn sheet work against the right-hand, taped photograph. On mobile, the photograph moves to the top.

The density control grows and shrinks the overprinted dots. Switching layers changes the spot pattern, while Original clears the plate.

## C — Signal Poster

Heavy Chivo makes the verdict the largest element. JetBrains Mono is reserved for scores, check numbers and times. Black and white establish the field, with safety orange for noteworthy evidence and controls. The oversized verdict reaches the left edge, the image meets the vertical grid line, and the evidence table spans the full width.

Layer changes snap immediately. Switch mock verdict changes the displayed finding and flips the entire black-white field while keeping the evidence accent orange.

## D — Survey Map

Fahkwang gives the text broad, open forms that complement the contour lines. Forest green and chartreuse echo a survey map. The specimen occupies the larger left field, with the verdict and ruled evidence to the right. Each contour control step adds a visible band to the selected mock layer.

## E — X-Ray Desk

Condensed Barlow suits the narrow verdict panel, which overlaps the specimen on desktop. Cool steel surfaces and deep navy frame a cyan diagnostic plate. A native range control moves the reveal boundary between the plate and the original image. The evidence table spans the entire width.

## F — Dispatch Board

Rubik gives the overlapping verdict ticket a compact, direct headline. Brick red holds the workspace, while yellow identifies selectable evidence points. The numbered markers sit directly on the image. Selecting a marker moves the inspection box and updates its plain-language note.

## Review

| Direction | Standalone HTML | Desktop screenshot | Mobile screenshot |
| --- | --- | --- | --- |
| A | [Darkroom](a.html) | [1440 px](a-1440.png) | [390 px](a-390.png) |
| B | [Riso Zine](b.html) | [1440 px](b-1440.png) | [390 px](b-390.png) |
| C | [Signal Poster](c.html) | [1440 px](c-1440.png) | [390 px](c-390.png) |
| D | [Survey Map](d.html) | [1440 px](d-1440.png) | [390 px](d-390.png) |
| E | [X-Ray Desk](e.html) | [1440 px](e-1440.png) | [390 px](e-390.png) |
| F | [Dispatch Board](f.html) | [1440 px](f-1440.png) | [390 px](f-390.png) |

Chrome verified the exact viewport widths, embedded font and image loading, zero horizontal overflow, layer buttons, settings, timeline selection, keyboard loupe, reduced-motion development replay, halftone density, and verdict inversion. The application UI, detector code, APIs, and scoring remain at the pre-prototype baseline.

The D, E and F Chrome checks also verified contour and reveal updates, selection of evidence markers, and clearing overlays in the Original layer at both widths.

Photograph reference is COCO image 524108, distributed in the local CocoGlide set and listed as CC BY 2.0 in its image license index. All inscriptions and evidence overlays are demonstration material. Font licenses are embedded next to their font assets.
