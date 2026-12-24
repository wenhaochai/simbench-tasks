RP=.0031          # pea radius (m), sphere of about the volume of a split pea
MP=1.33e3*4/3*3.14159265*RP**3   # pea mass (kg)
NPACK=15200
#    kn   mu_pp mu_pw roll_pp roll_pw  e   dt
PAR=[100., .5,   .2,   .15,   .05,   .3, 4e-4]
TP=.01            # spacing of the robot poses given to the solver (s)
LAG=0.            # video frame i shows the robot at t - LAG
RVIS=0.92          # drawn size of a pea / its contact size
SAT=155            # saturation or
CHR=62             # chroma that separates peas from the white box
SURF=[[.22,-.12,.033],[.22,-.05,.033],[.22,.02,.034],[.28,-.125,.024],[.32,-.126,.023],[.36,-.127,.026],[.40,-.127,.031],[.45,-.128,.036]]
SURFZ=.012         # added height
TBIAS=[0.00264, -0.00213, 0.01292] # fit of the tray in dev/1, where geom.py was measured
