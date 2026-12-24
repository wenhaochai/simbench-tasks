# VisualTuringTest: Simulating the World

Agents write code that recreates what a camera recorded. Results, figures and videos: https://wenhaochai.com/exps/visual-turing-test.html

- [`robotic/`](robotic/): the agent gets three real videos of a robot scene and writes a physical simulator, which must predict other real videos of the same scene. Tasks, data, score and the simulators that agents wrote.
- [`image/`](image/) and [`video/`](video/): the agent renders an everyday photograph or a clip of 5 seconds, and a judge tries to tell the render from the real one. Rules, prompts, the real photographs and clips.
