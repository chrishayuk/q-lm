# Causal attention intervention in FR (sentence model, no story memory)

Exploratory, 2026-12-05. `qlm block explain FR PREFIX --attend J` replaces the engine's route at the predicted position by weight 1 on word J (qlm PR #33). FR has no story memory, so the changes are attention's alone. Unedited output.

## `tom had a red ball and lucy had a blue ball , and tom played with the`

Engine's route: ball 5.4%, other 2.8%, toy 2.2%, big 1.8%, sun 1.7%

| attend to (position) | top 5 under the intervention | P(red) | P(blue) | P(ball) | P(yellow) |
|---|---|---|---|---|---|
| tom (1) | best 7.0%, dog 4.3%, little 3.7%, friends 3.6%, twins 3.1% | 0.3% | 0.1% | 0.3% | 0.1% |
| had (2) | most 32.1%, best 19.6%, fun 5.0%, perfect 2.1%, idea 1.9% | 0.9% | 0.2% | 0.2% | 0.5% |
| a (3) | boat 8.5%, little 6.6%, boy 6.0%, cat 5.5%, dog 5.5% | 0.7% | 0.1% | 3.1% | 0.1% |
| **red** (4) | yellow 41.8%, green 8.0%, red 7.1%, blue 6.8%, shiny 4.0% | 7.1% | 6.8% | 2.5% | 41.8% |
| ball (5) | floor 6.5%, dog 6.4%, car 3.5%, water 2.6%, bear 2.5% | 1.8% | 2.0% | 2.0% | 0.8% |
| and (6) | other 4.9%, sun 4.3%, little 3.7%, dog 3.0%, motor 2.9% | 0.1% | 0.3% | 0.5% | 0.3% |
| lucy (7) | bird 4.6%, best 4.5%, little 3.0%, park 3.0%, puppy 2.3% | 0.2% | 0.1% | 0.1% | 0.0% |
| had (8) | most 32.1%, best 19.6%, fun 5.0%, perfect 2.1%, idea 1.9% | 0.9% | 0.2% | 0.2% | 0.5% |
| a (9) | boat 8.5%, little 6.6%, boy 6.0%, cat 5.5%, dog 5.5% | 0.7% | 0.1% | 3.1% | 0.1% |
| **blue** (10) | yellow 32.4%, green 12.7%, blue 9.8%, red 7.6%, shiny 5.1% | 7.6% | 9.8% | 1.5% | 32.4% |
| ball (11) | floor 6.5%, dog 6.4%, car 3.5%, water 2.6%, bear 2.5% | 1.8% | 2.0% | 2.0% | 0.8% |
| , (12) | little 13.1%, bird 3.7%, boy 3.3%, wind 2.2%, bear 2.2% | 0.0% | 0.0% | 1.0% | 0.3% |
| and (13) | other 4.9%, sun 4.3%, little 3.7%, dog 3.0%, motor 2.9% | 0.1% | 0.3% | 0.5% | 0.3% |
| tom (14) | best 7.0%, dog 4.3%, little 3.7%, friends 3.6%, twins 3.1% | 0.3% | 0.1% | 0.3% | 0.1% |
| played (15) | game 26.0%, day 8.8%, garden 5.0%, park 4.8%, ball 2.9% | 0.0% | 0.0% | 2.9% | 0.0% |
| with (16) | other 6.1%, blocks 3.2%, ball 3.0%, smile 3.0%, big 2.0% | 0.9% | 0.6% | 3.0% | 0.5% |

Continuations (same seed 1; T 0.8, top-p 0.9; FR, no memory), from the top word chosen:

- engine's route → **ball**: ball . / he was so happy to have her . /
- attend **red** → **yellow**: yellow collar . / they had been to the park , the little girl was so happy . /
- attend **blue** → **yellow**: yellow collar . / they had been to the park , the little girl was so happy . /

## `the girl had a big red hat and a small green bag , and she put on her`

Engine's route: shoes 8.0%, face 5.1%, hand 3.0%, bed 2.5%, hands 2.3%

| attend to (position) | top 5 under the intervention | P(red) | P(green) | P(hat) | P(bag) |
|---|---|---|---|---|---|
| the (1) | friends 11.2%, friend 5.7%, mom 5.6%, parents 4.2%, brother 4.0% | 1.4% | 0.5% | 0.1% | 0.1% |
| girl (2) | mommy 18.3%, parents 7.5%, mom 7.2%, face 5.1%, family 5.1% | 0.0% | 0.0% | 0.1% | 0.0% |
| had (3) | own 46.4%, best 8.5%, favorite 4.8%, friends 3.0%, hair 2.6% | 0.4% | 0.0% | 0.1% | 0.0% |
| a (4) | special 18.1%, friend 7.4%, little 5.7%, house 3.3%, family 3.0% | 1.5% | 0.4% | 0.2% | 0.7% |
| big (5) | red 8.3%, mom 6.8%, parents 5.5%, blue 4.3%, green 4.2% | 8.3% | 4.2% | 1.0% | 0.2% |
| **red** (6) | yellow 36.3%, red 10.4%, green 6.6%, blue 4.0%, hat 3.8% | 10.4% | 6.6% | 3.8% | 0.0% |
| **hat** (7) | mom 8.7%, head 5.4%, face 5.3%, hand 4.1%, hat 4.1% | 0.7% | 1.4% | 4.1% | 0.1% |
| and (8) | friends 17.1%, mom 15.2%, mommy 8.8%, dad 6.0%, mum 5.4% | 0.1% | 0.0% | 0.1% | 0.0% |
| a (9) | special 18.1%, friend 7.4%, little 5.7%, house 3.3%, family 3.0% | 1.5% | 0.4% | 0.2% | 0.7% |
| small (10) | parents 10.4%, mom 6.4%, red 5.5%, dog 5.1%, cat 4.7% | 5.5% | 1.2% | 0.7% | 0.1% |
| **green** (11) | yellow 32.8%, green 9.3%, red 7.7%, blue 3.9%, hat 2.3% | 7.7% | 9.3% | 2.3% | 0.0% |
| **bag** (12) | toys 14.2%, mom 7.4%, face 6.3%, favorite 5.9%, room 5.6% | 0.1% | 0.0% | 0.1% | 0.1% |
| , (13) | mom 34.6%, mommy 14.7%, mum 4.8%, dad 4.1%, parents 3.7% | 0.0% | 0.0% | 0.0% | 0.0% |
| and (14) | friends 17.1%, mom 15.2%, mommy 8.8%, dad 6.0%, mum 5.4% | 0.1% | 0.0% | 0.1% | 0.0% |
| she (15) | mom 65.8%, mommy 6.0%, mum 3.2%, parents 2.4%, dad 2.3% | 0.1% | 0.0% | 0.0% | 0.0% |
| put (16) | shoes 7.8%, toys 7.7%, hand 6.5%, hands 5.1%, pocket 2.9% | 1.1% | 0.1% | 0.6% | 1.9% |
| on (17) | face 24.4%, way 14.2%, adventure 10.2%, shoes 5.7%, journey 5.3% | 0.0% | 0.0% | 0.0% | 0.0% |

Continuations (same seed 1; T 0.8, top-p 0.9; FR, no memory), from the top word chosen:

- engine's route → **shoes**: shoes and went back to the park . / she asked it if it was a great day . /
- attend **red** → **yellow**: yellow dress up . / i can see the man , so he decided to give it . /
- attend **hat** → **mom**: mom and they both watched . / then he said , " mom , she noticed that he wanted to go on her dad was very proud of her bedroom and she decided to share it with a bucket . /
- attend **green** → **yellow**: yellow dress up . / i can see the man , so he decided to give it . /
- attend **bag** → **toys**: toys and use a toy . / then he said , " mom , she noticed that he wanted to go on her dad was very proud of her bedroom and she decided to share it with a bucket . /

## `the dog wanted to play with the cat , so the dog ran to the`

Engine's route: park 11.0%, store 3.5%, kitchen 2.5%, tree 2.0%, other 1.4%

| attend to (position) | top 5 under the intervention | P(park) | P(cat) | P(dog) | P(tree) |
|---|---|---|---|---|---|
| the (1) | girl 8.6%, boy 8.3%, dog 4.2%, man 4.1%, boat 3.9% | 0.0% | 2.5% | 4.2% | 0.5% |
| **dog** (2) | cat 21.6%, dog 8.7%, little 3.5%, best 3.4%, bear 2.1% | 0.2% | 21.6% | 8.7% | 0.3% |
| wanted (3) | best 3.7%, slide 3.2%, little 2.1%, show 2.0%, new 1.9% | 1.5% | 0.3% | 0.2% | 0.4% |
| to (4) | park 50.6%, store 10.8%, surprise 5.2%, top 3.0%, hospital 2.3% | 50.6% | 0.1% | 0.1% | 0.5% |
| **play** (5) | game 29.1%, piano 7.1%, day 6.2%, ball 5.8%, swings 3.5% | 3.4% | 0.3% | 0.3% | 0.1% |
| with (6) | other 6.2%, blocks 3.2%, ball 3.0%, smile 3.0%, big 2.0% | 0.1% | 0.3% | 0.9% | 0.1% |
| the (7) | girl 8.6%, boy 8.3%, dog 4.2%, man 4.1%, boat 3.9% | 0.0% | 2.5% | 4.2% | 0.5% |
| **cat** (8) | cat 14.4%, dog 7.1%, little 4.3%, best 3.3%, squirrel 2.6% | 0.1% | 14.4% | 7.1% | 0.3% |
| , (9) | little 13.4%, bird 3.8%, boy 3.4%, bear 2.2%, wind 2.2% | 0.0% | 1.7% | 1.7% | 0.0% |
| so (10) | little 25.0%, girl 9.7%, boy 2.9%, princess 2.2%, wind 1.9% | 0.2% | 0.1% | 1.7% | 0.1% |
| the (11) | girl 8.6%, boy 8.3%, dog 4.2%, man 4.1%, boat 3.9% | 0.0% | 2.5% | 4.2% | 0.5% |
| **dog** (12) | cat 21.6%, dog 8.7%, little 3.5%, best 3.4%, bear 2.1% | 0.2% | 21.6% | 8.7% | 0.3% |
| ran (13) | slide 3.8%, kitchen 3.3%, grass 2.2%, boat 2.1%, hill 2.0% | 1.5% | 0.0% | 0.3% | 1.6% |
| to (14) | park 50.6%, store 10.8%, surprise 5.2%, top 3.0%, hospital 2.3% | 50.6% | 0.1% | 0.1% | 0.5% |

Continuations (same seed 1; T 0.8, top-p 0.9; FR, no memory), from the top word chosen:

- engine's route → **park**: park . / he was so happy to have her . /
- attend **dog** → **cat**: cat and very excited to go for the moon . / the little girl was so happy . /
- attend **play** → **game**: game . / he was so happy to have her . /
- attend **cat** → **cat**: cat and very excited to go for the moon . / the little girl was so happy . /

