"""Shared hand and material calibration. Hand lengths in mm, angles in
 degrees, delays in samples @ 10 Hz. Contact solver and cameras use SI.
"""
LEFT = dict(mcpLag=3.3, turn=1.25, sweep=56, shift=37, pitch=-.80, lever=.015,
            roll=.14, fd=-1.38, lift=18, yaw=-.10, brace=.36, openTip=23,
            handroll=-.035, tilt=.62, pronation=.36, skew=.155, twist=19,
            slope=19, gx=18.5, gy=-9.4, gz=-43.4, delay=-.2, side=.015,
            palmTilt=.045, drop=-.045, thumbSpin=1.08, thumbSpread=.625,
            thumbLift=.09, thumbSlide=.65, lateral=-.09)
RIGHT = dict(delay=.11, sharp=1.70, fd=.49, gx=75.6, gy=-38.4, gz=8,
             p0=19, p1=55.6, gap=34.1, bend=6.15, scoop=5.1, yaw=6,
             dz=-3.1, up=-.80)
PHYS = dict(gripK=1550, gripD=3.4, gripMu=.38, gripS=0., gripT=3.,
            handle0=.174, handle1=.274, bevel=.006, halfWidth=.016,
            shaft=.015, contour=.003, netRoll=.001, mb=.0067, netT=3.5,
            rimD=1.9, ballRoll=.00013, sag=.00045, netZ=-.0001, rail=.01285,
            tableD=4.4, rimMu=.745, netMu=.55, netD=.38, ballS=185)
