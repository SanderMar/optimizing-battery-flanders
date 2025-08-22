# Optimizing a Home Battery in Flanders

This repository contains the code used in my Master's thesis for the University
of Antwerp (2024-2025). The thesis looks at the applicability of Reinforcement
Learning to control a home battery in order to reduce electricity costs, in an
environment with solar panels, hourly electricity prices and the Flemish
capacity tariff as introduced in 2023.

For this, a controller was developed and trained using the DQN algorithm. The
trained controller was tested in a realistic simulation environment using
historic data.

## Abstract (Dutch)

Wereldwijd wordt het energielandschap aangepast, er wordt meer ingezet op
duurzame alternatieven om energie te produceren. Ondertussen willen huishoudens
hun elektriciteitskosten zoveel mogelijk verminderen, een belangrijke speler
hierbij zijn PV-systemen. Steeds meer huishoudens beschikken over deze
systemen. Het verbruik van de huishoudens en de productie van de PV-systemen
zijn echter meestal niet op elkaar afgestemd, dit maakt dat de huishoudens niet
het meeste uit hun PV-installatie halen. Verder kan dit ook leiden tot
problemen op het elektriciteitsnet, doordat er een te hoog aanbod is vergeleken
met de vraag. In Vlaanderen werden twee elementen geïntroduceerd om de
belasting van het elektriciteitsnet te beperken. Het eerste element is het
capaciteitstarief, dit is een deel van de elektriciteitskosten dat afhangt van
het piekvermogen van een huishouden. Het tweede element zijn dynamische
energiecontracten waarbij de elektriciteitsprijs ieder uur wordt bepaald op
basis van de marktprijs. De installatie van een thuisbatterij kan ervoor zorgen
dat de geproduceerde energie efficiënter wordt gebruikt. Deze batterij kan ook
worden gebruikt om te besparen op de elektriciteitskosten aan de hand van de
twee genoemde elementen. Om dit efficiënt te laten verlopen is een slim systeem
nodig om de batterij te beheren. In situaties met of PV-panelen, of een
dynamisch energiecontract of de combinatie van beide, heeft onderzoek het
potentieel van RL-gebaseerde batterijbeheersystemen aangetoond. In dit werk
wordt het potentieel van RL-gebaseerde beheersystemen onderzocht in een
situatie met PV-panelen, een dynamisch energiecontract en het Vlaamse
capaciteitstarief. Gebruikmakend van het DQN-algoritme werd hiervoor een
prototype ontworpen. Het prototype werd getest in een realistische
simulatieomgeving en werd vergeleken met enkele simpele, niet-RL-gebaseerde
algoritmen. Gebruik van dit prototype in de simulatie gaf een daling van de
elektriciteitskosten vergeleken met een situatie zonder thuisbatterij. De beste
baseline bespaarde een extra 4\% ten opzichte van het prototype. Verder werd er
aangetoond dat er nog ruimte voor verbetering is. Dit toont aan dat
RL-gebaseerde batterijbeheersystemen potentieel hebben in een situatie met
PV-panelen, een dynamisch energiecontract en het capaciteitstarief, maar dat er
nog nood is aan verder onderzoek.

## Installation

All results for given in the thesis were generated on a Linux system with an
AMD Ryzen 7 9700X CPU and using Python 3.13.7.

To install the required packages, run:

```bash
> pip install -r requirements.txt
```

To get [TensorFlow](https://www.tensorflow.org/) support in Python 3.13.7 at
the time of writing, the [tf-nightly](https://pypi.org/project/tf-nightly/)
library was used with version 2.20.0.dev20250526. This version may not be
available in the future.

## Usage

The structure of the repository is explained in the following section.

To run one of the scripts, use the following command:

```bash
> python <directory>/<script>.py
```

For help with the tuning and training steps, a shell script for each is
provided. These run all the scripts for the relevant step in order. Note that
these can take a long time to fully complete.

```bash
> ./tune.sh
> ./train.sh
```

## Structure

The `hems` directory contains the code for the simulation environment and
various helpers to run the training and evaluation of the RL agent. The models
are tuned using the scripts in the `tuning` directory. After this, the models
are trained using the scripts in the `training` directory. Finally, the
different experiments can be run using the scripts in the `run` directory.

For tuning, first the episode length was tuned using the
`tune/episodelength.py` script. After this, the usage scaling factor for the
reward was tuned using the `tune/scaling.py` script. Finally, the DQN
hyperparameters were tuned using the `tune/dqnparams.py` script.

## Disclaimer

This document is an examination document that has not been corrected for any
errors identified. Without prior written permission of both the supervisor(s)
and the author(s), any copying, copying, using or realizing this publication or
parts thereof is prohibited. For requests for information regarding the copying
and/or use and/or realisation of parts of this publication, please contact to
the university at which the author is registered. Prior written permission from
the supervisor(s) is also required for the use for industrial or commercial
utility of the (original) methods, products, circuits and programs described in
this thesis, and for the submission of this publication for participation in
scientific prizes or competitions. This document is in accordance with the
faculty regulations related to this examination document and the Code of
Conduct. The text has been reviewed by the supervisor and the attendant.
