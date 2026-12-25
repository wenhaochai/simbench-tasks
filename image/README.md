# VisualTuringTest: image track

An agent gets a text and writes code that renders a picture. One judge compares the picture with the real photograph and decides whether it passes for real. Astra 6.3 was judged without labels: it passed when the judge took the render for the real one.

- `prompts/`: the full prompt of each question, rules included.
- `RULES.md`: the rules alone. `RULES_rebuild.md`: the rules of `img4_portrait`, where the agent gets the real photograph itself and rebuilds it.
- `real/`: the real photographs. Do not show them to an agent, except for `img4_portrait`.

## Sources

The photographs are scaled to 1536 pixels on the long side (the portrait: 1024) and saved as JPG; nothing else is changed. The licence of each file is that of its source.

| Question | File | Source | Author | Licence |
|---|---|---|---|---|
| [Old open ship](prompts/img1_oldship.md) | [img1_oldship.jpg](real/img1_oldship.jpg) | [Saga Oseberg Details Gunwale, shroud pin, wood deck, oares in oareholes (årer i hull), rowers' stools (skamler), dory (bom,rå) Viking ship replica 2012 Tønsberg harbour Norway 2019-08-27 05561.jpg](<https://commons.wikimedia.org/wiki/File:Saga_Oseberg_Details_Gunwale,_shroud_pin,_wood_deck,_oares_in_oareholes_(%C3%A5rer_i_hull),_rowers%27_stools_(skamler),_dory_(bom,r%C3%A5)_Viking_ship_replica_2012_T%C3%B8nsberg_harbour_Norway_2019-08-27_05561.jpg>) | Wolfmann | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| [Seafood shop at dusk](prompts/img2_seafood.md) | [img2_seafood.jpg](real/img2_seafood.jpg) | [20150912최광모DSC02395.JPG](<https://commons.wikimedia.org/wiki/File:20150912%EC%B5%9C%EA%B4%91%EB%AA%A8DSC02395.JPG>) | 최광모 | [CC0](https://creativecommons.org/publicdomain/zero/1.0/) |
| [Table in a curry shop](prompts/img3_table.md) | [img3_table.jpg](real/img3_table.jpg) | [Curry Up @ Jingumae (11932313856).jpg](<https://commons.wikimedia.org/wiki/File:Curry_Up_@_Jingumae_(11932313856).jpg>) | Guilhem Vellut from Annecy, France | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| [Portrait (rebuild)](prompts/img4_portrait.md) | [img4_portrait.jpg](real/img4_portrait.jpg) | [Portrait of Wenhao Chai](<https://wenhaochai.com>) | Wenhao Chai | Own portrait |
| [Sleeping cat](prompts/img5_cat.md) | [img5_cat.jpg](real/img5_cat.jpg) | [Cat sleep.jpg](<https://commons.wikimedia.org/wiki/File:Cat_sleep.jpg>) | Broc | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) |
| [Living room](prompts/img6_room.md) | [img6_room.jpg](real/img6_room.jpg) | [ALeichem -IMG 0082.JPG](<https://commons.wikimedia.org/wiki/File:ALeichem_-IMG_0082.JPG>) | Aleichem | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) |
| [Engine bay](prompts/img7_engine.md) | [img7_engine.jpg](real/img7_engine.jpg) | [483 DLTC engine.jpg](<https://commons.wikimedia.org/wiki/File:483_DLTC_engine.jpg>) | Raisahabone | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| [Yard with a poultry pen](prompts/img8_yard.md) | [img8_yard.jpg](real/img8_yard.jpg) | [Corral 09 cenital Actual.JPG](<https://commons.wikimedia.org/wiki/File:Corral_09_cenital_Actual.JPG>) | Lanntaron | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) |
