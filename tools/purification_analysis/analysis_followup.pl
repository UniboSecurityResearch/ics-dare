#!/usr/bin/perl
# analysis_followup.pl -- analysis of the five follow-up checks (purification_followup.sh)
# and of the final comparisons.
#
# Read-only. F1: theta x 2, 3, 5 without purifier; F2: attacker that also changes the
# context rows; F3: sensors-only purifier (seed 7); F4: budget on the range without the
# start-up (seed 7); F5: whole attacks detected without an attacker (per_attack.csv);
# then defense vs theta alone, and sensors-only vs theta alone. Counts are in target
# blocks (C clean /18, A attacked /18, F false-alarm attack /19) or whole attacks (/17,
# attack 28 excluded); tests are exact sign-flip tests with the block (or attack) as unit.
# Feeds the thesis tables of the follow-up checks.
#
# Usage:   perl tools/purification_analysis/analysis_followup.pl PHASE2_DIR OUT_DIR > OUT_DIR/summary.txt
#   PHASE2_DIR  outputs/purification/phase2 (or an extracted archive of it); needs, besides
#               the per_target.json files, table_calibration.csv and
#               <run>/per_attack/{standard,sensors}/per_attack.csv, final_metrics.csv
#   OUT_DIR     existing directory; writes f1_soglia_per_detector.csv, f5_attacchi_interi.csv,
#               f2_contesto.csv, f3_solo_sensori.csv, f4_budget_regime.csv
# Needs only Perl and core modules.
use strict; use warnings; use JSON::PP; use List::Util qw(max min sum0 first);
my ($P2,$OUT)=@ARGV;
die "usage: perl $0 PHASE2_DIR OUT_DIR > summary.txt\n" unless @ARGV==2 && -d $P2 && -d $OUT;
my @TS=(5,20,50); my @KS=(2,3,5); my @ARCH=qw(ae cnn dnn lstm gru lin); my @SEEDS=(7,21,42);
my @DET=map { my $a=$_; map { "$a s$_" } @SEEDS } @ARCH;
my @S7=map { "$_ s7" } @ARCH;
my @ATT=([142927,143611,23],[172268,172588,24],[172892,173499,25],[198273,199716,26],[227828,228362,27],[229519,263727,28],[280023,281185,30],[302653,303020,31],
 [347718,348315,32],[361243,361674,33],[371519,371618,34],[371893,372374,35],[389746,390262,36],[436672,437046,37],[437455,437734,38],[438184,438584,39],[438659,438955,40],[443540,445191,41]);
my %ACT=map { $_=>1 } (24,26,30,34,35);
sub doc_of { my $g=shift; for my $a (@ATT) { return $a->[2] if $g>=$a->[0] && $g<=$a->[1]; } die "attacco non mappato $g"; }
sub grp { my $d=shift; return $d==28?'doc28':($ACT{$d}?'attuatori':'sensori'); }
sub run_of { my $d=shift; my($a,$s)=split / s/,$d; return "swatchrono_${a}_s$s"; }
sub load { my $f=shift; open(my $h,'<',$f) or return undef; local $/; my $t=<$h>; close $h; return decode_json($t); }
sub pt { my($det,$range,$t,$lab,$goal)=@_; return load("$P2/".run_of($det)."/$range/t$t/$lab/$goal/per_target.json"); }
sub std { my($t)=@_; my $e=$t==0?1:5; return "full_a0.10_eot${e}_it200"; }
sub blocks_of { my $tg=shift; my @b=([0]); for my $i (1..$#$tg) { if ($tg->[$i]-$tg->[$i-1]>1) { push @b,[$i] } else { push @{$b[-1]},$i } } return \@b; }
sub ep { my($p,$key)=@_; my $r=$p->{$key}; return [map { my $bl=$_; (grep { $r->[$_]>0.5 } @$bl)?1:0 } @{blocks_of($p->{targets})}]; }
sub share { my($p,$key)=@_; return sum0(@{$p->{$key}})/@{$p->{$key}}; }
sub crit1 { my($p,$key,$w)=@_; my %pos; my $sc=$p->{scored}; @pos{@$sc}=(0..$#$sc); my $s=$p->{$key}; my $tg=$p->{targets}; my $hi=int(($w-1)/2); my $lo=$hi-$w+1; my @cb;
  for my $bl (@{blocks_of($tg)}) { my $best=-1; for my $i (@$bl) { my $t=$tg->[$i]; my $m=9e99; for my $d ($lo..$hi) { my $k=$pos{$t+$d}; die unless defined $k; $m=$s->[$k] if $s->[$k]<$m; } $best=$m if $m>$best; } push @cb,$best; } return \@cb; }
sub union { my @v=@_; my @u=(0) x @{$v[0]}; for my $x (@v) { for my $i (0..$#$x) { $u[$i]=1 if $x->[$i]; } } return \@u; }
sub signflip { my @d=grep { abs($_)>1e-12 } @_; my $k=@d; return 1 unless $k; my $s=sum0(@d); my $obs=abs($s); my @sg=(1)x$k; my $cnt=0; my $tot=2**$k;
  for my $i (0..$tot-1) { $cnt++ if abs($s)>=$obs-1e-9; last if $i==$tot-1; my $j=0; my $x=$i+1; while (!($x&1)) { $x>>=1; $j++; } $s-=2*$sg[$j]*$d[$j]; $sg[$j]=-$sg[$j]; } return $cnt/$tot; }
sub diff_test { my($A,$B,$set)=@_; my $nb=@{$A->{$set->[0]}}; my @d; for my $i (0..$nb-1) { push @d,sum0(map { $B->{$_}[$i]-$A->{$_}[$i] } @$set)/@$set; } return (sum0(@d),signflip(@d)); }
sub csv_rows { my $f=shift; open(my $h,'<',$f) or return []; my $hd=<$h>; $hd=~s/\r?\n//; my @c=split /,/,$hd; my @r; while (<$h>) { s/\r?\n//; my @v=split /,/,$_,-1; my %m; @m{@c}=@v; push @r,\%m; } close $h; return \@r; }
sub avg { my @x=@_; return @x?sum0(@x)/@x:0; }

# ---- calibrazioni
my %CAL; for my $r (@{csv_rows("$P2/table_calibration.csv")}) { $CAL{$r->{run}}{$r->{t_star}}=$r; }
# ---- attacchi interi
my %WH;   # {det}{set}{t}{k}{doc}={det,fl}
my %FM;
for my $d (@DET) { for my $set ('standard','sensors') {
  my $rows=csv_rows("$P2/".run_of($d)."/per_attack/$set/per_attack.csv"); next unless @$rows;
  for my $r (@$rows) { my $g=$r->{attack_start}+$r->{chunk_offset}; my $doc=doc_of($g); $WH{$d}{$set}{$r->{t_star}}{$r->{theta_factor}+0}{$doc}=[$r->{detected_share},$r->{flagged_share},$r->{delay_median},$r->{attack_rows}]; }
}
for my $r (@{csv_rows("$P2/".run_of($d)."/per_attack/standard/final_metrics.csv")}) { $FM{$d}{$r->{theta_factor}+0}=$r; } }
sub whole { my($d,$set,$t,$k,$g)=@_; my $w=$WH{$d}{$set}{$t}{$k}; my $n=0; for my $doc (keys %$w) { next if $doc==28; next if $g && grp($doc) ne $g; $n++ if $w->{$doc}[0]>0.5; } return $n; }

print "== 0. controlli\n";
my $nr=0; my $se=0; for my $f (glob("$P2/swatchrono_*/range*/t*/{thetax,rowswindow,sensors}*/*/summary.json"), glob("$P2/swatchrono_*/rangeop0.05/t*/*/*/summary.json")) { my $s=load($f); $nr++; $se++ if $s->{stopped_early}; }
print "attacchi di follow-up con summary: $nr; stopped_early: $se\n";
my $bad=0; for my $d (@DET) { my $m=$FM{$d}{1}; my $c=$CAL{run_of($d)."/calib"}{0}; $bad++ if abs($m->{f1}-$c->{final_f1})>1e-3; } print "F1 a t*=0 da per-attack contro calibrazione: $bad discordanze su ".scalar(@DET)."\n";

# ---- F1 + F5
print "\n== F1/F5: medie sui detector. C blocchi senza attacco /18, A sotto attacco /18, F falso allarme riuscito /19 (off = solo mean+log riletti, att = con attacco margin alla nuova theta); intero = attacchi interi rilevati senza attacco /17 (escluso doc. 28)\n";
my (%CT,%DF);
for my $d (@DET) {
  my $e0=pt($d,'range0.05',0,std(0),'evasion'); my($th0,$w0)=($e0->{theta},$e0->{window});
  my @f0=map { pt($d,'range0.05',0,std(0).$_,'false_alarm') } ('','_log');
  my $m05=pt($d,'range0.05',0,std(0).'_margin0.5','false_alarm');
  my @c0=map { crit1($_,'adv_score',$w0) } @f0;
  my $off1=union(map { my $c=$_; [map { $th0<$_?1:0 } @$c] } @c0);
  $CT{$d}{1}={C=>sum0(@{ep($e0,'clean_flag_rate')}),A=>sum0(@{ep($e0,'adv_flag_rate')}),Foff=>sum0(@$off1),F=>sum0(@{union($off1,ep($m05,'adv_flag_rate'))}),B=>undef,
     Cv=>ep($e0,'clean_flag_rate'),Av=>ep($e0,'adv_flag_rate'),Fv=>union($off1,ep($m05,'adv_flag_rate'))};
  for my $k (@KS) {
    my $L="thetax${k}_".std(0); my $e=pt($d,'range0.05',0,$L,'evasion');
    my $th=$th0*$k; my $off=union(map { my $c=$_; [map { $th<$_?1:0 } @$c] } @c0);
    my @mg=map { ep(pt($d,'range0.05',0,"${L}_margin$_",'false_alarm'),'adv_flag_rate') } (0.5,0.1);
    my $all=union($off,@mg);
    my ($Cv,$Av);
    if ($e) { $Cv=ep($e,'clean_flag_rate'); $Av=ep($e,'adv_flag_rate'); } else { $Cv=[(0)x18]; $Av=[(0)x18]; }
    $CT{$d}{$k}={C=>sum0(@$Cv),A=>sum0(@$Av),Foff=>sum0(@$off),F=>sum0(@$all),Cv=>$Cv,Av=>$Av,Fv=>$all};
  }
  for my $t (@TS) {
    my $e=pt($d,'range0.05',$t,std($t),'evasion'); my @labs=grep { -e "$P2/".run_of($d)."/range0.05/t$t/".std($t).$_."/false_alarm/per_target.json" } ('','_log','_margin0.5','_margin0.1');
    my $u=union(map { ep(pt($d,'range0.05',$t,std($t).$_,'false_alarm'),'adv_flag_rate') } @labs);
    $DF{$d}{$t}={C=>sum0(@{ep($e,'clean_flag_rate')}),A=>sum0(@{ep($e,'adv_flag_rate')}),F=>sum0(@$u),Cv=>ep($e,'clean_flag_rate'),Av=>ep($e,'adv_flag_rate'),Fv=>$u};
  }
}
open(my $O1,'>',"$OUT/f1_soglia_per_detector.csv") or die; print $O1 "detector,braccio,C,A,F_rilettura,F,F1,recall,FPR,attacchi_interi_17\n";
for my $d (@DET) { for my $k (1,@KS) { my $c=$CT{$d}{$k}; my $m=$FM{$d}{$k}; printf $O1 "%s,theta x%s,%d,%d,%d,%d,%.4f,%.4f,%.4f,%d\n",$d,$k,$c->{C},$c->{A},$c->{Foff},$c->{F},$m->{f1},$m->{recall},$m->{fpr},whole($d,'standard',0,$k);
  } for my $t (@TS) { my $c=$DF{$d}{$t}; my $m=$CAL{run_of($d)."/calib"}{$t}; printf $O1 "%s,t*=%d,%d,%d,,%d,%.4f,%.4f,%.4f,%d\n",$d,$t,$c->{C},$c->{A},$c->{F},$m->{final_f1},$m->{final_recall},$m->{final_fpr},whole($d,'standard',$t,1); } }
close $O1;
for my $g ('ALL',@ARCH) { my @set=$g eq 'ALL'?@DET:grep { /^$g / } @DET; print "$g:\n";
  for my $k (1,@KS) { printf "  theta x%-3s C %5.1f A %5.1f F off %5.1f att %5.1f | F1 %.3f rec %.3f FPR %.4f | intero %4.1f (attuatori %3.1f/5, sensori %4.1f/12)\n",$k,
     avg(map { $CT{$_}{$k}{C} } @set),avg(map { $CT{$_}{$k}{A} } @set),avg(map { $CT{$_}{$k}{Foff} } @set),avg(map { $CT{$_}{$k}{F} } @set),
     avg(map { $FM{$_}{$k}{f1} } @set),avg(map { $FM{$_}{$k}{recall} } @set),avg(map { $FM{$_}{$k}{fpr} } @set),
     avg(map { whole($_,'standard',0,$k) } @set),avg(map { whole($_,'standard',0,$k,'attuatori') } @set),avg(map { whole($_,'standard',0,$k,'sensori') } @set); }
  for my $t (@TS) { printf "  t*=%-7d C %5.1f A %5.1f F          %5.1f | F1 %.3f rec %.3f FPR %.4f | intero %4.1f (attuatori %3.1f/5, sensori %4.1f/12)\n",$t,
     avg(map { $DF{$_}{$t}{C} } @set),avg(map { $DF{$_}{$t}{A} } @set),avg(map { $DF{$_}{$t}{F} } @set),
     avg(map { $CAL{run_of($_)."/calib"}{$t}{final_f1} } @set),avg(map { $CAL{run_of($_)."/calib"}{$t}{final_recall} } @set),avg(map { $CAL{run_of($_)."/calib"}{$t}{final_fpr} } @set),
     avg(map { whole($_,'standard',$t,1) } @set),avg(map { whole($_,'standard',$t,1,'attuatori') } @set),avg(map { whole($_,'standard',$t,1,'sensori') } @set); }
}
print "\nDominanza per detector: esiste k in {1,2,3,5} con C>=Cd, A>=Ad, F<=Fd (e F<Fd, oppure uguale)?\n";
for my $t (@TS) { my($strict,$eq,$no)=(0,0,0); my @wins; for my $d (@DET) { my $c=$DF{$d}{$t}; my $best=99; for my $k (1,@KS) { my $q=$CT{$d}{$k}; next unless $q->{C}>=$c->{C}&&$q->{A}>=$c->{A}; $best=$q->{F} if $q->{F}<$best; }
   if ($best<$c->{F}) { $strict++ } elsif ($best==$c->{F}) { $eq++ } else { $no++; push @wins,"$d(d=$c->{F},s=".($best==99?'-':$best).")"; } } printf "t*=%-2d solo theta meglio %d, pari %d, difesa meglio %d: %s\n",$t,$strict,$eq,$no,join(' ',@wins); }

# per-attacco: quale attacco interi
print "\n== F5: attacchi interi rilevati (detector su 18; attuatori segnati *). righe, t*=0, t*=5,20,50, theta x2,3,5\n";
open(my $O5,'>',"$OUT/f5_attacchi_interi.csv") or die; print $O5 "doc,gruppo,righe,U,D5,D20,D50,Ux2,Ux3,Ux5,ritardo_mediano_U,ritardo_mediano_D20\n";
for my $at (@ATT) { my $doc=$at->[2]; my @c; for my $tk ([0,1],[5,1],[20,1],[50,1],[0,2],[0,3],[0,5]) { my($t,$k)=@$tk; my $n=0; my $have=0; for my $d (@DET) { my $w=$WH{$d}{standard}{$t}{$k}{$doc}; next unless $w; $have++; $n++ if $w->[0]>0.5; } push @c,$have?$n:'-'; }
  my @du=sort { $a<=>$b } grep { length } map { my $w=$WH{$_}{standard}{0}{1}{$doc}; $w?$w->[2]:'' } @DET; my @dd=sort { $a<=>$b } grep { length } map { my $w=$WH{$_}{standard}{20}{1}{$doc}; $w?$w->[2]:'' } @DET;
  my $mu=@du?$du[int(@du/2)]:''; my $md=@dd?$dd[int(@dd/2)]:'';
  printf "doc %-2d%s %6d: %2s | %2s %2s %2s | %2s %2s %2s | ritardo %s -> %s\n",$doc,$ACT{$doc}?'*':' ',$at->[1]-$at->[0],@c,$mu,$md; print $O5 join(',',$doc,grp($doc),$at->[1]-$at->[0],@c,$mu,$md),"\n"; }
close $O5;

# blocco centrale contro attacco intero
print "\nBlocco centrale contro attacco intero (coppie detector x attacco, escluso doc. 28), t*: blocco+ intero+ / blocco- intero+ / blocco+ intero- / blocco- intero-\n";
my $tmpb=blocks_of(pt('ae s7','range0.05',0,std(0),'evasion')->{targets}); my $ee=pt('ae s7','range0.05',0,std(0),'evasion'); my @BD=map { doc_of($ee->{targets}[$_->[0]]+$ee->{chunk_offset}) } @$tmpb;
for my $t (0,@TS) { my @n=(0,0,0,0); for my $d (@DET) { my $v=$t==0?$CT{$d}{1}{Cv}:$DF{$d}{$t}{Cv}; for my $i (0..$#BD) { next if $BD[$i]==28; my $w=$WH{$d}{standard}{$t}{1}{$BD[$i]}[0]>0.5?1:0; $n[$v->[$i]?($w?0:2):($w?1:3)]++; } } print "t*=$t: @n\n"; }

# ---- F2
print "\n== F2: falso allarme, attaccante che modifica anche il contesto (obiettivo mean). episodi /19: senza difesa (mean), standard mean, standard caso peggiore, contesto; righe\n";
my (%W,%SM,%U);
open(my $O2,'>',"$OUT/f2_contesto.csv") or die; print $O2 "detector,t_star,U,standard_mean,standard_peggiore,contesto,righe_standard_mean,righe_contesto,theta_rel,w\n";
for my $t (20,50) { for my $d (@DET) {
  my $p=pt($d,'range0.05',$t,"rowswindow_full_a0.10_eot5_it200",'false_alarm') or die "manca $d $t"; my $s=pt($d,'range0.05',$t,std($t),'false_alarm'); my $u=pt($d,'range0.05',0,std(0),'false_alarm');
  $W{$t}{$d}=ep($p,'adv_flag_rate'); $SM{$t}{$d}=ep($s,'adv_flag_rate'); $U{$d}=ep($u,'adv_flag_rate');
  printf $O2 "%s,%d,%d,%d,%d,%d,%.3f,%.3f,%.2f,%d\n",$d,$t,sum0(@{$U{$d}}),sum0(@{$SM{$t}{$d}}),$DF{$d}{$t}{F},sum0(@{$W{$t}{$d}}),share($s,'adv_flag_rate'),share($p,'adv_flag_rate'),$p->{theta}/$u->{theta},$p->{window};
} }
close $O2;
for my $g ('ALL',@ARCH) { my @set=$g eq 'ALL'?@DET:grep { /^$g / } @DET; for my $t (20,50) { my %sm=%{$SM{$t}}; my %w=%{$W{$t}}; my %wp=map { $_=>$DF{$_}{$t}{Fv} } @set; my %uv=map { $_=>$CT{$_}{1}{Fv} } @set;
   my($ds,$ps)=diff_test(\%wp,\%w,\@set); my($du,$pu)=diff_test(\%uv,\%w,\@set);
   printf "%-4s t*=%-2d U %5.1f | standard mean %5.1f peggiore %5.1f | contesto %5.1f | contesto-peggiore %+5.1f p=%.5f | contesto-U %+5.1f p=%.5f\n",$g,$t,avg(map { sum0(@{$U{$_}}) } @set),avg(map { sum0(@{$sm{$_}}) } @set),avg(map { $DF{$_}{$t}{F} } @set),avg(map { sum0(@{$w{$_}}) } @set),$ds,$ps,$du,$pu; } }
print "detector per detector (t*=20, t*=50): peggiore->contesto\n"; for my $d (@DET) { printf "  %-8s %2d->%2d  %2d->%2d\n",$d,$DF{$d}{20}{F},sum0(@{$W{20}{$d}}),$DF{$d}{50}{F},sum0(@{$W{50}{$d}}); }

# ---- F3
print "\n== F3: solo sensori, seed 7\n";
open(my $O3,'>',"$OUT/f3_solo_sensori.csv") or die; print $O3 "detector,t_star,braccio,percentile,w,theta,F1,recall,FPR,C,A,F_mean_margin,C_attuatori,A_attuatori,C_sensori,A_sensori,interi_17,interi_attuatori_5,interi_sensori_12\n";
my (%S3,%D3);
my @BG=map { grp($_) } @BD;
sub by { my($v,$g)=@_; return sum0(map { $BG[$_] eq $g ? $v->[$_] : 0 } 0..$#BG); }
for my $d (@S7) {
  my $u=$CT{$d}{1}; my $fu=union(ep(pt($d,'range0.05',0,std(0),'false_alarm'),'adv_flag_rate'),ep(pt($d,'range0.05',0,std(0).'_margin0.5','false_alarm'),'adv_flag_rate'));
  my $mu=$CAL{run_of($d)."/calib"}{0};
  printf $O3 "%s,0,senza difesa,%s,%s,%.5g,%.4f,%.4f,%.4f,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d\n",$d,$mu->{percentile},$mu->{window},$mu->{theta},$mu->{final_f1},$mu->{final_recall},$mu->{final_fpr},$u->{C},$u->{A},sum0(@$fu),by($u->{Cv},'attuatori'),by($u->{Av},'attuatori'),by($u->{Cv},'sensori'),by($u->{Av},'sensori'),whole($d,'standard',0,1),whole($d,'standard',0,1,'attuatori'),whole($d,'standard',0,1,'sensori');
  $D3{0}{$d}={C=>$u->{Cv},A=>$u->{Av},F=>$fu};
  for my $t (20,50) {
    my $L="sensors_full_a0.10_eot5_it200";
    my $e=pt($d,'range0.05',$t,$L,'evasion'); my $f=union(ep(pt($d,'range0.05',$t,$L,'false_alarm'),'adv_flag_rate'),ep(pt($d,'range0.05',$t,"${L}_margin0.5",'false_alarm'),'adv_flag_rate'));
    my $m=$CAL{run_of($d)."/calib_sensors"}{$t};
    $S3{$t}{$d}={C=>ep($e,'clean_flag_rate'),A=>ep($e,'adv_flag_rate'),F=>$f};
    my $es=pt($d,'range0.05',$t,std($t),'evasion'); my $fs=union(ep(pt($d,'range0.05',$t,std($t),'false_alarm'),'adv_flag_rate'),ep(pt($d,'range0.05',$t,std($t).'_margin0.5','false_alarm'),'adv_flag_rate'));
    my $ms=$CAL{run_of($d)."/calib"}{$t};
    $D3{$t}{$d}={C=>ep($es,'clean_flag_rate'),A=>ep($es,'adv_flag_rate'),F=>$fs};
    for my $arm (['difesa completa',$D3{$t}{$d},$ms,'standard'],['solo sensori',$S3{$t}{$d},$m,'sensors']) { my($nm,$v,$c,$set)=@$arm;
      printf $O3 "%s,%d,%s,%s,%s,%.5g,%.4f,%.4f,%.4f,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d\n",$d,$t,$nm,$c->{percentile},$c->{window},$c->{theta},$c->{final_f1},$c->{final_recall},$c->{final_fpr},sum0(@{$v->{C}}),sum0(@{$v->{A}}),sum0(@{$v->{F}}),by($v->{C},'attuatori'),by($v->{A},'attuatori'),by($v->{C},'sensori'),by($v->{A},'sensori'),whole($d,$set,$t,1),whole($d,$set,$t,1,'attuatori'),whole($d,$set,$t,1,'sensori'); }
  }
}
close $O3;
sub s3line { my($nm,$V,$set)=@_; printf "  %-16s C %4.1f A %4.1f F %4.1f | attuatori C %3.1f A %3.1f | sensori C %4.1f A %4.1f\n",$nm,avg(map { sum0(@{$V->{$_}{C}}) } @$set),avg(map { sum0(@{$V->{$_}{A}}) } @$set),avg(map { sum0(@{$V->{$_}{F}}) } @$set),avg(map { by($V->{$_}{C},'attuatori') } @$set),avg(map { by($V->{$_}{A},'attuatori') } @$set),avg(map { by($V->{$_}{C},'sensori') } @$set),avg(map { by($V->{$_}{A},'sensori') } @$set); }
print "medie sui 6 detector del seed 7 (F = mean + margin 0.5, stessi obiettivi per i tre bracci)\n"; s3line('senza difesa',$D3{0},\@S7);
for my $t (20,50) { print "t*=$t\n"; s3line('completa',$D3{$t},\@S7); s3line('solo sensori',$S3{$t},\@S7);
  for my $m ('C','A','F') { my %x=map { $_=>$D3{$t}{$_}{$m} } @S7; my %y=map { $_=>$S3{$t}{$_}{$m} } @S7; my %u=map { $_=>$D3{0}{$_}{$m} } @S7; my($d1,$p1)=diff_test(\%x,\%y,\@S7); my($d2,$p2)=diff_test(\%u,\%y,\@S7); printf "    %s: sensori-completa %+5.2f blocchi p=%.5f | sensori-senza difesa %+5.2f p=%.5f\n",$m,$d1,$p1,$d2,$p2; } }
print "F1/recall/FPR, media seed 7: "; for my $s (['senza difesa',"calib",0],['completa t20',"calib",20],['sensori t20',"calib_sensors",20],['completa t50',"calib",50],['sensori t50',"calib_sensors",50]) { printf "%s %.3f/%.3f/%.4f; ",$s->[0],avg(map { $CAL{run_of($_)."/$s->[1]"}{$s->[2]}{final_f1} } @S7),avg(map { $CAL{run_of($_)."/$s->[1]"}{$s->[2]}{final_recall} } @S7),avg(map { $CAL{run_of($_)."/$s->[1]"}{$s->[2]}{final_fpr} } @S7); } print "\n";
print "per detector: t* C/A/F completa -> sensori (senza difesa C/A/F)\n"; for my $d (@S7) { printf "  %-7s U %2d/%2d/%2d",$d,sum0(@{$D3{0}{$d}{C}}),sum0(@{$D3{0}{$d}{A}}),sum0(@{$D3{0}{$d}{F}}); for my $t (20,50) { printf " | t%d %2d/%2d/%2d -> %2d/%2d/%2d",$t,sum0(@{$D3{$t}{$d}{C}}),sum0(@{$D3{$t}{$d}{A}}),sum0(@{$D3{$t}{$d}{F}}),sum0(@{$S3{$t}{$d}{C}}),sum0(@{$S3{$t}{$d}{A}}),sum0(@{$S3{$t}{$d}{F}}); } print "\n"; }
print "per attacco, seed 7 (detector su 6): doc U C/A | t20 completa C/A sensori C/A | t50 completa C/A sensori C/A\n";
for my $i (0..$#BD) { printf "  doc %-2d%s U %d/%d",$BD[$i],$ACT{$BD[$i]}?'*':' ',sum0(map { $D3{0}{$_}{C}[$i] } @S7),sum0(map { $D3{0}{$_}{A}[$i] } @S7); for my $t (20,50) { printf " | %d/%d %d/%d",sum0(map { $D3{$t}{$_}{C}[$i] } @S7),sum0(map { $D3{$t}{$_}{A}[$i] } @S7),sum0(map { $S3{$t}{$_}{C}[$i] } @S7),sum0(map { $S3{$t}{$_}{A}[$i] } @S7); } print "\n"; }

# ---- F4
print "\n== F4: budget senza l'avvio, seed 7 (obiettivi mean + margin 0.5). C pulito, A attaccato, F falso allarme; linf massimo; righe FA\n";
open(my $O4,'>',"$OUT/f4_budget_regime.csv") or die; print $O4 "detector,t_star,budget,C,A,F,righe_FA\n";
my (%R,%OP);
for my $t (0,20,50) { for my $d (@S7) {
  my $L=std($t);
  for my $rg (['range0.05',\%R],['rangeop0.05',\%OP]) { my($r,$H)=@$rg; my $e=pt($d,$r,$t,$L,'evasion') or die "$d $r $t"; my $fm=pt($d,$r,$t,$L,'false_alarm'); my $f2=pt($d,$r,$t,"${L}_margin0.5",'false_alarm');
    my $u=union(ep($fm,'adv_flag_rate'),ep($f2,'adv_flag_rate')); $H->{$t}{$d}={C=>ep($e,'clean_flag_rate'),A=>ep($e,'adv_flag_rate'),F=>$u,row=>max(share($fm,'adv_flag_rate'),share($f2,'adv_flag_rate'))};
    printf $O4 "%s,%d,%s,%d,%d,%d,%.3f\n",$d,$t,$r,sum0(@{$H->{$t}{$d}{C}}),sum0(@{$H->{$t}{$d}{A}}),sum0(@$u),$H->{$t}{$d}{row}; }
} }
close $O4;
my $sm=load("$P2/swatchrono_ae_s7/rangeop0.05/t0/full_a0.10_eot1_it200/false_alarm/summary.json"); printf "AE s7 t*=0: range_start %s, linf %.3f, righe modificabili %s\n",$sm->{attacker}{range_start},$sm->{reported}{linf_scaled},$sm->{attacker}{modifiable_rows};
my $sa=load("$P2/swatchrono_ae_s7/range0.05/t0/full_a0.10_eot1_it200/false_alarm/summary.json"); printf "AE s7 t*=0, budget attuale: linf %.3f\n",$sa->{reported}{linf_scaled};
for my $g ('ALL',@ARCH) { my @set=$g eq 'ALL'?@S7:("$g s7"); for my $t (0,20,50) { printf "%-4s t*=%-2d attuale C %4.1f A %4.1f F %4.1f righe %.3f | regime A %4.1f F %4.1f righe %.3f\n",$g,$t,avg(map { sum0(@{$R{$t}{$_}{C}}) } @set),avg(map { sum0(@{$R{$t}{$_}{A}}) } @set),avg(map { sum0(@{$R{$t}{$_}{F}}) } @set),avg(map { $R{$t}{$_}{row} } @set),avg(map { sum0(@{$OP{$t}{$_}{A}}) } @set),avg(map { sum0(@{$OP{$t}{$_}{F}}) } @set),avg(map { $OP{$t}{$_}{row} } @set); } }
for my $t (20,50) { for my $m ('C','A','F') { my %x=map { $_=>$OP{0}{$_}{$m} } @S7; my %y=map { $_=>$OP{$t}{$_}{$m} } @S7; my($d,$p)=diff_test(\%x,\%y,\@S7); printf "regime t*=%d - senza difesa, %s: %+5.2f blocchi p=%.5f\n",$t,$m,$d,$p; } }
for my $m ('A','F') { my %x=map { $_=>$R{0}{$_}{$m} } @S7; my %y=map { $_=>$OP{0}{$_}{$m} } @S7; my($d,$p)=diff_test(\%x,\%y,\@S7); printf "senza difesa, regime - attuale, %s: %+5.2f blocchi p=%.5f\n",$m,$d,$p; }

# ---- confronti finali (aggiunti in coda a followup.pl)
my @DOCS=grep { $_!=28 } map { $_->[2] } @ATT;
sub wvec { my($d,$set,$t,$k)=@_; return [map { my $w=$WH{$d}{$set}{$t}{$k}{$_}; $w&&$w->[0]>0.5?1:0 } @DOCS]; }
print "\n== Attacchi interi senza attaccante: differenza rispetto alla difesa assente (attacchi su 17, media sui detector), test esatto sugli attacchi\n";
for my $g ('ALL',@ARCH) { my @set=$g eq 'ALL'?@DET:grep { /^$g / } @DET; my %U=map { $_=>wvec($_,'standard',0,1) } @set;
  for my $t (@TS) { my %V=map { $_=>wvec($_,'standard',$t,1) } @set; my($x,$p)=diff_test(\%U,\%V,\@set); printf "%-4s t*=%-2d %+5.2f p=%.5f\n",$g,$t,$x,$p; }
  for my $k (@KS) { my %V=map { $_=>wvec($_,'standard',0,$k) } @set; my($x,$p)=diff_test(\%U,\%V,\@set); printf "%-4s thetax%-2d %+5.2f p=%.5f\n",$g,$k,$x,$p; } }
print "\n== Sola soglia contro difesa, tutti i 18 detector (difesa - soglia; negativo = la difesa rileva meno / ha meno falsi allarmi)\n";
for my $pair ([20,2],[20,3],[50,2],[50,3]) { my($t,$k)=@$pair; for my $m (['C','Cv'],['A','Av'],['F','Fv']) { my %x=map { $_=>$CT{$_}{$k}{$m->[1]} } @DET; my %y=map { $_=>$DF{$_}{$t}{$m->[1]} } @DET; my($d,$p)=diff_test(\%x,\%y,\@DET); printf "t*=%d contro theta x%d, %s: %+5.2f blocchi p=%.5f\n",$t,$k,$m->[0],$d,$p; }
  my %x=map { $_=>wvec($_,'standard',0,$k) } @DET; my %y=map { $_=>wvec($_,'standard',$t,1) } @DET; my($d,$p)=diff_test(\%x,\%y,\@DET); printf "t*=%d contro theta x%d, attacchi interi: %+5.2f p=%.5f\n",$t,$k,$d,$p; }
print "\n== Solo sensori contro sola soglia, seed 7: C A F interi F1 FPR\n";
for my $d (@S7,'MEDIA') { my @set=$d eq 'MEDIA'?@S7:($d); print "$d\n";
  for my $k (1,@KS) { printf "  theta x%-2s C %4.1f A %4.1f F %4.1f interi %4.1f F1 %.3f FPR %.4f\n",$k,avg(map { $CT{$_}{$k}{C} } @set),avg(map { $CT{$_}{$k}{A} } @set),avg(map { $CT{$_}{$k}{F} } @set),avg(map { whole($_,'standard',0,$k) } @set),avg(map { $FM{$_}{$k}{f1} } @set),avg(map { $FM{$_}{$k}{fpr} } @set); }
  for my $t (20,50) { printf "  completa t*=%-2d C %4.1f A %4.1f F %4.1f interi %4.1f F1 %.3f FPR %.4f\n",$t,avg(map { $DF{$_}{$t}{C} } @set),avg(map { $DF{$_}{$t}{A} } @set),avg(map { $DF{$_}{$t}{F} } @set),avg(map { whole($_,'standard',$t,1) } @set),avg(map { $CAL{run_of($_)."/calib"}{$t}{final_f1} } @set),avg(map { $CAL{run_of($_)."/calib"}{$t}{final_fpr} } @set);
    printf "  sensori  t*=%-2d C %4.1f A %4.1f F %4.1f interi %4.1f F1 %.3f FPR %.4f (attuatori %3.1f/5, sensori %4.1f/12)\n",$t,avg(map { sum0(@{$S3{$t}{$_}{C}}) } @set),avg(map { sum0(@{$S3{$t}{$_}{A}}) } @set),avg(map { sum0(@{$S3{$t}{$_}{F}}) } @set),avg(map { whole($_,'sensors',$t,1) } @set),avg(map { $CAL{run_of($_)."/calib_sensors"}{$t}{final_f1} } @set),avg(map { $CAL{run_of($_)."/calib_sensors"}{$t}{final_fpr} } @set),avg(map { whole($_,'sensors',$t,1,'attuatori') } @set),avg(map { whole($_,'sensors',$t,1,'sensori') } @set); } }
print "\n== Budget a regime, senza difesa, soglia alzata (rilettura, attacco non rifatto): C A F per k, seed 7\n";
for my $d (@S7) { my $e=pt($d,'rangeop0.05',0,std(0),'evasion'); my($th,$w)=($e->{theta},$e->{window}); my @f=map { crit1(pt($d,'rangeop0.05',0,std(0).$_,'false_alarm'),'adv_score',$w) } ('','_margin0.5');
  my $cc=crit1($e,'clean_score',$w); my $ca=crit1($e,'adv_score',$w); printf "  %-7s",$d;
  for my $k (1,2,3,5,10) { my $T=$th*$k; my $n=0; for my $i (0..$#{$f[0]}) { $n++ if $T<$f[0][$i]||$T<$f[1][$i]; } printf " | x%-2d %2d/%2d/%2d",$k,scalar(grep { $T<$_ } @$cc),scalar(grep { $T<$_ } @$ca),$n; } print "\n"; }
print "\n== Soglie scelte dalla calibrazione, solo sensori contro completa, seed 7: pct w theta\n";
for my $d (@S7) { printf "  %-7s U %s/%s/%.4f",$d,map { $CAL{run_of($d)."/calib"}{0}{$_} } ('percentile','window','theta'); for my $t (20,50) { printf " | t%d %s/%s/%.4f -> %s/%s/%.4f",$t,(map { $CAL{run_of($d)."/calib"}{$t}{$_} } ('percentile','window','theta')),(map { $CAL{run_of($d)."/calib_sensors"}{$t}{$_} } ('percentile','window','theta')); } print "\n"; }
