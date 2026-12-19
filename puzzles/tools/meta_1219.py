import json,csv
V=[ # n,file,type,grid,h1,h2,voice,vline,title,angle,searchterms,ans
(47,'arrow_6x6','spinning arrow','6x6 (36)',"ONE ARROW IS A REBEL / WHICH ARROW SPINS THE OTHER WAY?","deepgram aura-2-andromeda-en","Every arrow spins one way. Almost. Find the rebel.","Spot the Rebel Arrow | Hard Brain Teaser for Adults #Shorts","Spot the Rebel Arrow","find the odd one out puzzle, hard brain teaser for adults, spot the difference puzzle, optical illusion puzzle","Every arrow spins the same way except one. Watch the 36 arrows and find the one turning the other way."),
(48,'backclock_5x5','backwards clock','5x5 (25)',"CHECK EVERY CLOCK / WHICH CLOCK RUNS BACKWARDS?","deepgram aura-2-asteria-en","Study every clock. One of them is running backwards.","Which Clock Runs Backwards? 25 Clocks Brain Teaser Challenge #Shorts","Which Clock Runs Backwards","clock puzzle, brain teaser challenge, find the odd one out, visual puzzle for adults","Twenty five clocks are ticking. One of them runs backwards. Study the hands and find it."),
(49,'bulb_7x7','bulb never lights','7x7 (49)',"A WALL OF BULBS / WHICH ONE NEVER LIGHTS UP?","speechify alicia","A wall of bulbs. One refuses to light. Spot it fast.","Find the Bulb That Never Lights | 49 Bulbs Visual Puzzle #Shorts","Find the Bulb That Never Lights","spot the difference puzzle, find the odd one out, visual puzzle, observation test","Forty nine bulbs flicker on and off. One bulb never lights up. Can you spot it before the loop restarts?"),
(50,'orbit_4x4','orbiting dot','4x4 (16)',"16 DOTS. 1 REBEL. / WHICH DOT ORBITS THE WRONG WAY?","speechify anthony","Sixteen dots, one rebel. Which one orbits the wrong way?","16 Dots, One Orbits the Wrong Way | Easy Eye Test Puzzle #Shorts","Find the Dot Going the Wrong Way","easy eye test, find the odd one out puzzle, spot the difference, quick brain teaser","Sixteen dots circle their boxes. One circles the other direction. An easy eye test to start your day."),
(51,'pulse_5x5','pulsing circle','5x5 (25)',"NOT EVERYTHING PULSES / FIND THE CIRCLE THAT NEVER PULSES","speechify george","Everything is pulsing except one circle. Do you see it?","Find the Circle That Never Pulses | Visual Focus Puzzle #Shorts","Find the Circle That Never Pulses","focus test, visual puzzle, concentration puzzle, find the odd one out","Twenty five circles pulse in and out. One stays the same size. A quick focus and concentration test."),
(52,'spinner_7x7','spinner','7x7 (49)',"LOOK AT THE SPINNERS / WHICH ONE TURNS THE OTHER WAY?","speechify harper_32","Forty nine spinners. One turns against the rest. Where is it?","49 Spinners, One Turns the Other Way | Hard Find the Odd One Out #Shorts","Find the Odd Spinner","hard find the odd one out, hard brain teaser, spot the difference puzzle, visual attention test","Forty nine spinners turn together. One turns against the rest. A hard odd one out puzzle."),
(53,'bounce_6x6','bouncing ball','6x6 (36)',"ONE BALL IS LATE / WHICH BALL BOUNCES SLOWER?","speechify dominic_32","These balls bounce together, but one is late. Which one?","Which Ball Bounces Slower? Quick Attention Test Puzzle #Shorts","Which Ball Bounces Slower","attention test, visual puzzle, spot the difference, brain teaser for adults","Thirty six balls bounce in rhythm. One bounces slower than the others. A quick attention test."),
(54,'frozenclock_4x4','frozen clock','4x4 (16)',"ONE CLOCK IS STUCK / FIND THE FROZEN CLOCK","azure en-US-Ava:DragonHDLatestNeural","Sixteen clocks. One is stuck in time. Can you find it?","Which of the 16 Clocks Is Stuck? Easy Spot the Odd One Out Puzzle #Shorts","Which Clock Is Stuck","spot the odd one out, easy puzzle, observation test, clock puzzle","Sixteen clocks tick along. One has stopped. An easy observation puzzle you can solve in seconds."),
(55,'arrow_7x7','spinning arrow','7x7 (49)',"7 BY 7 EYE TEST / WHICH ARROW TURNS THE WRONG WAY?","azure en-US-Andrew:DragonHDLatestNeural","Seven by seven arrows. One turns the wrong way. Go.","7x7 Arrow Puzzle: Which One Turns the Wrong Way? Eye Test for Adults #Shorts","Arrow Eye Test","eye test for adults, arrow puzzle, find the odd one out, hard visual puzzle","Forty nine arrows spin. One turns the other way. A hard eye test for adults."),
]
YT=['09:00','10:30','12:00','13:30','15:00','16:30','18:00','19:30','21:00']
TT={1:'11:00',4:'15:00',7:'19:00'}   # videos index 1,4,7 (2nd,5th,8th)
IG={2:'12:30',5:'16:30',8:'20:30'}
TTT={1:"can you find the backwards clock? brain teaser",4:"which circle never pulses? hard focus puzzle",7:"which clock is stuck? odd one out puzzle"}
def desc(v):
    n,f,t,g,hook,voice,vl,title,short,terms,angle=v
    base=title.replace(' #Shorts','')
    tags=[w.strip() for w in terms.split(',')]
    return (f"Comment your answer! Can you find it? Write the column letter and row number in the comments (example: C4).\n\n"
    f"{angle}\n\nHOW TO PLAY: Watch the grid for a few seconds. Every cell behaves the same way except one. Find the odd one out and comment its spot using the letters across the top and the numbers down the side. Rewatch the loop as many times as you need.\n\n"
    f"{base}. If you enjoy {terms}, this channel posts a new puzzle every day.\n\n"
    "Think you were fast? Tell us how long it took you in the comments. Like and subscribe for a new brain teaser every day!\n\n"
    "#Shorts #BrainTeaser #Puzzle #OddOneOut")
def tags(v):
    t=[x.strip() for x in v[9].split(',')]
    return t+['brain teaser','puzzle','shorts','find the odd one out','spot the difference','visual puzzle','puzzles for adults'][:max(0,12-len(t))]
if __name__=='__main__':
    print(json.dumps([dict(n=v[0],desc=desc(v),tags=tags(v)) for v in V])[:300])
