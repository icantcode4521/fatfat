#!/bin/bash
# usage: mix_story.sh video.mp4 voice.wav atempo out.mp4 "whoosh times space-sep" "rumble times space-sep"
V=$1; A=$2; AT=$3; OUT=$4; WH=($5); RU=($6)
IN=(-i "$V" -i "$A" -f lavfi -t 31 -i "anoisesrc=color=brown:amplitude=0.5:sample_rate=44100")
FC="[1:a]atempo=$AT,adelay=450|450,volume=1.6,apad=whole_dur=31[v];[2:a]volume=0.22,lowpass=f=600[bed]"
MIX="[v][bed]"; n=2; k=0
for w in "${WH[@]}"; do
 IN+=(-f lavfi -t 1 -i "anoisesrc=color=white:amplitude=0.6:sample_rate=44100"); n=$((n+1)); ms=$(python3 -c "print(int(($w-0.3)*1000))")
 FC+=";[$n:a]highpass=f=500,lowpass=f=5000,afade=t=in:d=0.3,afade=t=out:st=0.3:d=0.5,volume=0.5,adelay=$ms|$ms,apad=whole_dur=31[w$k]"; MIX+="[w$k]"; k=$((k+1))
done
for r in "${RU[@]}"; do
 IN+=(-f lavfi -t 2 -i "anoisesrc=color=brown:amplitude=1.0:sample_rate=44100"); n=$((n+1)); ms=$(python3 -c "print(int($r*1000))")
 FC+=";[$n:a]lowpass=f=140,afade=t=in:d=0.2,afade=t=out:st=0.4:d=1.6,volume=1.2,adelay=$ms|$ms,apad=whole_dur=31[r$k]"; MIX+="[r$k]"; k=$((k+1))
done
IN+=(-f lavfi -t 1.5 -i "sine=frequency=659:sample_rate=44100"); n=$((n+1))
FC+=";[$n:a]afade=t=in:d=0.1,afade=t=out:st=0.2:d=1.3,volume=0.12,adelay=29000|29000,apad=whole_dur=31[st]"; MIX+="[st]"
FC+=";${MIX}amix=inputs=$((k+3)):duration=first:normalize=0,volume=1.8dB,alimiter=limit=0.88:level=disabled,volume=-0.3dB,atrim=0:31[a]"
ffmpeg -y -loglevel error "${IN[@]}" -filter_complex "$FC" -map 0:v -map "[a]" -c:v copy -c:a aac -b:a 160k -t 31 "$OUT"
