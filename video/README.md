# VisualTuringTest: video track

An agent gets a text and writes code that renders a film. One judge compares the film with the real clip of 5 seconds and decides whether it passes for real. Astra 6.3 was judged without labels: it passed when the judge took the rendered film for the real one.

- `prompts/`: the full prompt of each question, rules included.
- `RULES.md`: the rules alone. `RULES_rebuild.md`: the rules of `3_talk`, where the agent gets the real clip itself and rebuilds it.
- `real/`: the real clips. Do not show them to an agent, except for `3_talk`.

## Sources

Each clip is 5 seconds of the source, from the start time in the table, scaled to 720p, without sound; films with 50 or 60 frames a second are reduced to 25 or 30. The licence of each file is that of its source.

| Question | File | Source | Author | Licence | Start |
|---|---|---|---|---|---|
| [Waves on a beach](prompts/1_waves.md) | [1_waves.mp4](real/1_waves.mp4) | [Water waves in Herzliya beach.webm](<https://commons.wikimedia.org/wiki/File:Water_waves_in_Herzliya_beach.webm>) | דוד שי | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | 3 s |
| [Rain on a flooded path](prompts/2_puddle.md) | [2_puddle.mp4](real/2_puddle.mp4) | [20160208Hockenheim1.ogv](<https://commons.wikimedia.org/wiki/File:20160208Hockenheim1.ogv>) | AnRo0002 | [CC0](https://creativecommons.org/publicdomain/zero/1.0/) | 3 s |
| [Man who talks (rebuild)](prompts/3_talk.md) | [3_talk.mp4](real/3_talk.mp4) | [Steve speaking English, Mandarin, Spanish, Arabic, Portuguese, Russian, Japanese, and French.webm](<https://commons.wikimedia.org/wiki/File:Steve_speaking_English,_Mandarin,_Spanish,_Arabic,_Portuguese,_Russian,_Japanese,_and_French.webm>) | Steve Kaufmann, Wikitongues | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | 122.5 s |
| [Potter's wheel](prompts/4_potter.md) | [4_potter.mp4](real/4_potter.mp4) | [Eltzegintza prozesua.webm](<https://commons.wikimedia.org/wiki/File:Eltzegintza_prozesua.webm>) | Xslsan6 | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | 39 s |
| [Drive through an old town](prompts/5_street_drive.md) | [5_street_drive.mp4](real/5_street_drive.mp4) | [City Driving 4K- Kraków Poland 2024.webm](<https://commons.wikimedia.org/wiki/File:City_Driving_4K-_Krak%C3%B3w_Poland_2024.webm>) | Relaxing Roads 4K | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) | 330 s |
| [Snow ridge](prompts/6_snowridge.md) | [6_snowridge.mp4](real/6_snowridge.mp4) | [Climbing Triglav in the Winter (GoPro Footage of the Full Ascent).webm](<https://commons.wikimedia.org/wiki/File:%EF%B8%8FClimbing_Triglav_in_the_Winter_%EF%B8%8F(GoPro_Footage_of_the_Full_Ascent).webm>) | Jellis Vaes | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) | 1054.4 s |
| [Two pigeons](prompts/7_pigeons.md) | [7_pigeons.mp4](real/7_pigeons.mp4) | [Le baiser des pigeons.webm](<https://commons.wikimedia.org/wiki/File:Le_baiser_des_pigeons.webm>) | Thierry Dugnolle | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) | 9.2 s |
| [Wok on fire](prompts/8_wok.md) | [8_wok.mp4](real/8_wok.mp4) | [Cuisine au wok au Sun Sep (Beynost).webm](<https://commons.wikimedia.org/wiki/File:Cuisine_au_wok_au_Sun_Sep_(Beynost).webm>) | Benoît Prieur | [CC0](https://creativecommons.org/publicdomain/zero/1.0/) | 6 s |
