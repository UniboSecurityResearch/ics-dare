#!/usr/bin/perl
# analysis_blocks.pl -- attack x defense matrix, "theta/w alone" control and exact tests.
#
# Read-only analysis of the phase-2 records (the per_target.json written by
# main_purification.py attack, budget 0.05, final split, 18 detectors; also reads the
# variants of seed 7 for the P3 table). Feeds the thesis chapter on the purification
# results: the per-attack matrix (clean / attacked detection per attack block, undefended
# vs t* = 5, 20, 50), the control that re-thresholds the undefended scores offline
# (theta, w alone), and the exact tests (sign-flip on blocks, McNemar per detector).
#
# Usage:   perl tools/purification_analysis/analysis_blocks.pl PHASE2_DIR OUT_DIR > OUT_DIR/summary.txt
#   PHASE2_DIR  outputs/purification/phase2 (or an extracted archive of it)
#   OUT_DIR     existing directory; writes matrice_attacchi.csv, controllo_theta_w.csv,
#               test_esatti.csv (names kept from the thesis analysis, in Italian);
#               the text summary goes to standard output.
# Needs only Perl and core modules (JSON::PP, List::Util). Does not change any input.
# Deterministic: the only choice that used to depend on Perl's hash order (theta_rel in
# controllo_theta_w.csv, among thresholds with equal false-alarm count) now takes the
# largest such threshold.
use strict; use warnings; use JSON::PP; use List::Util qw(max min sum0 first);
my ($P2,$OUT)=@ARGV;
die "usage: perl $0 PHASE2_DIR OUT_DIR > summary.txt\n" unless @ARGV==2 && -d $P2 && -d $OUT;
my @WS=(1,3,5,10,20,30); my @TS=(5,20,50);
my @ARCH=qw(ae cnn dnn lstm gru lin); my @SEEDS=(7,21,42);
# attacchi della parte finale: inizio, fine, doc, bersaglio (data/SWAT/process_SWaT.py)
my @ATT=([142927,143611,23,'DPIT301'],[172268,172588,24,'P203/205'],[172892,173499,25,'LIT401'],[198273,199716,26,'P102/LIT301'],
 [227828,228362,27,'LIT401'],[229519,263727,28,'P302'],[280023,281185,30,'P101/MV201/LIT101'],[302653,303020,31,'LIT401'],
 [347718,348315,32,'LIT301'],[361243,361674,33,'LIT101'],[371519,371618,34,'P101'],[371893,372374,35,'P101'],[389746,390262,36,'LIT101'],
 [436672,437046,37,'FIT502'],[437455,437734,38,'AIT402/AIT502'],[438184,438584,39,'FIT401/AIT502'],[438659,438955,40,'FIT401'],[443540,445191,41,'LIT301']);

sub load { my $f=shift; open(my $h,'<',$f) or return undef; local $/; my $t=<$h>; close $h; return decode_json($t); }
sub dir_of { my($run,$t,$lab,$goal)=@_; my $e=$t==0?1:5; return "$P2/$run/range0.05/t$t/full_a0.10_eot${e}_it200$lab/$goal/per_target.json"; }
sub blocks_of { my $tg=shift; my @b=([0]); for my $i (1..$#$tg) { if ($tg->[$i]-$tg->[$i-1]>1) { push @b,[$i] } else { push @{$b[-1]},$i } } return \@b; }

# soglia critica di ogni blocco per ogni w: il blocco ha una riga segnalata sse theta < crit.
# Regola: np.convolve(det, ones(w), 'same') // w, cioe' i punteggi da i+hi-w+1 a i+hi con hi=(w-1)//2.
sub crit {
  my($p,$key)=@_; my %pos; my $sc=$p->{scored}; @pos{@$sc}=(0..$#$sc); my $s=$p->{$key};
  my $b=blocks_of($p->{targets}); my %out; my $tg=$p->{targets};
  for my $w (@WS) {
    my $hi=int(($w-1)/2); my $lo=$hi-$w+1; my @cb; my $ok=1;
    BL: for my $bl (@$b) {
      my $best=-1;
      for my $i (@$bl) {
        my $t=$tg->[$i]; my $m=9e99;
        for my $d ($lo..$hi) { my $k=$pos{$t+$d}; if (!defined $k) { $ok=0; last BL; } $m=$s->[$k] if $s->[$k]<$m; }
        $best=$m if $m>$best;
      }
      push @cb,$best;
    }
    $out{$w}=\@cb if $ok;
  }
  return \%out;
}
# episodio come in tools/purification_per_target.py: almeno un target segnalato nella maggioranza delle estrazioni
sub ep { my($p,$key)=@_; my $b=blocks_of($p->{targets}); my $r=$p->{$key}; return [map { my $bl=$_; (grep { $r->[$_]>0.5 } @$bl)?1:0 } @$b]; }
sub count { my($c,$th)=@_; return scalar grep { $th<$_ } @$c; }

my (%EV,%FA);
for my $s (@SEEDS) { for my $a (@ARCH) {
  my $run="swatchrono_${a}_s$s"; my $det="$a s$s";
  for my $t (0,@TS) {
    my $e=load(dir_of($run,$t,'','evasion')) or die "manca evasion $run t$t";
    $EV{$det}{$t}=$e;
    for my $lab ('','_log','_margin0.5','_margin0.1') { my $f=load(dir_of($run,$t,$lab,'false_alarm')); next unless $f; $FA{$det}{$t}{$lab}=$f; }
  }
}}
my @DET=map { my $a=$_; map { "$a s$_" } @SEEDS } @ARCH;

# ---------- PUNTO 1
my $b0=blocks_of($EV{'ae s7'}{0}{targets}); my @DOC;
for my $bl (@$b0) { my $g=$EV{'ae s7'}{0}{targets}[$bl->[0]]+$EV{'ae s7'}{0}{chunk_offset}; my $A=first { $g>=$_->[0] && $g<=$_->[1] } @ATT; die "blocco non mappato $g" unless $A; push @DOC,$A; }
my (%UC,%UA,%DC,%DA);
for my $d (@DET) {
  $UC{$d}=ep($EV{$d}{0},'clean_flag_rate'); $UA{$d}=ep($EV{$d}{0},'adv_flag_rate');
  for my $t (@TS) { $DC{$d}{$t}=ep($EV{$d}{$t},'clean_flag_rate'); $DA{$d}{$t}=ep($EV{$d}{$t},'adv_flag_rate'); }
}
my $NB=scalar @$b0;
open(my $M,'>',"$OUT/matrice_attacchi.csv") or die;
print $M "doc,bersaglio,righe,U_pulito,U_attaccato,".join(',',map { ("D${_}_pulito","D${_}_attaccato") } @TS).",mediana_score_su_theta_t0\n";
for my $i (0..$NB-1) {
  my @m;
  for my $d (@DET) {
    my $p=$EV{$d}{0}; my $bl=blocks_of($p->{targets})->[$i]; my %pos; @pos{@{$p->{scored}}}=(0..$#{$p->{scored}});
    my @r=sort { $a<=>$b } map { $p->{clean_score}[$pos{$p->{targets}[$_]}]/$p->{theta} } @$bl; push @m,$r[int(@r/2)];
  }
  @m=sort { $a<=>$b } @m; my $A=$DOC[$i];
  my @c=(sum0(map { $UC{$_}[$i] } @DET),sum0(map { $UA{$_}[$i] } @DET));
  for my $t (@TS) { push @c,sum0(map { $DC{$_}{$t}[$i] } @DET),sum0(map { $DA{$_}{$t}[$i] } @DET); }
  print $M join(',',$A->[2],$A->[3],$A->[1]-$A->[0],@c,sprintf("%.2f",$m[int(@m/2)])),"\n";
}
close $M;
print "== PUNTO 1: coppie detector x blocco rilevate senza difesa e senza attacco\n";
for my $t (@TS) {
  my($n,$L,$H,$LH)=(0,0,0,0);
  for my $d (@DET) { for my $i (0..$NB-1) { next unless $UC{$d}[$i]; $n++; my $l=!$DC{$d}{$t}[$i]; my $h=!$UA{$d}[$i]; $L++ if $l; $H++ if $h; $LH++ if $l&&$h; } }
  printf "t*=%-2d base %d; persi dalla purificazione %d; nascosti dall'attaccante senza difesa %d; entrambi %d; P(nascosto|perso)=%.3f P(nascosto|non perso)=%.3f\n",
    $t,$n,$L,$H,$LH,($L?$LH/$L:0),(($n-$L)?($H-$LH)/($n-$L):0);
}

# ---------- PUNTO 2
print "\n== PUNTO 2: controllo\n";
sub pts {
  my($det,$t,$labs)=@_; my $e=$EV{$det}{$t}; my $cc=crit($e,'clean_score'); my $ca=crit($e,'adv_score'); my %fc;
  for my $lab (@$labs) {
    my $f=$FA{$det}{$t}{$lab} or next; my $c=crit($f,'adv_score');
    for my $w (keys %$c) { if (!$fc{$w}) { $fc{$w}=[@{$c->{$w}}] } else { for my $i (0..$#{$c->{$w}}) { $fc{$w}[$i]=max($fc{$w}[$i],$c->{$w}[$i]); } } }
  }
  my @pts;
  for my $w (@WS) {
    next unless $cc->{$w}&&$ca->{$w}&&$fc{$w};
    my %v=(0=>1);
    for my $x (@{$cc->{$w}},@{$ca->{$w}},@{$fc{$w}}) { next if $x<=0; $v{$x}=1; $v{$x*(1-1e-9)}=1; }
    for my $th (sort { $b<=>$a } keys %v) { push @pts,[$w,$th,count($cc->{$w},$th),count($ca->{$w},$th),count($fc{$w},$th)]; }
  }
  return \@pts;
}
open(my $C,'>',"$OUT/controllo_theta_w.csv") or die;
print $C "detector,t_star,w_difesa,theta_difesa,w_0,theta_0,C0,A0,F0,Cd,Ad,Fd,F0_stessa_rilevazione,F0_stessa_ril_e_attacco,theta_rel,w_ctrl,Fd_frontiera_a_C0,F0_frontiera_a_C0\n";
my ($val_bad,$val_tot,%AGG)=(0,0);
for my $det (@DET) {
  my $p0=pts($det,0,['','_log']); my $e0=$EV{$det}{0}; my($th0,$w0)=($e0->{theta},$e0->{window});
  my $cc0=crit($e0,'clean_score'); my $ca0=crit($e0,'adv_score');
  my ($C0,$A0)=(count($cc0->{$w0},$th0),count($ca0->{$w0},$th0));
  my $F0own=max(map { my $f=$FA{$det}{0}{$_}; $f?count(crit($f,'adv_score')->{$w0},$th0):0 } ('','_log','_margin0.5'));
  $val_tot++; $val_bad++ if sum0(@{ep($e0,'clean_flag_rate')})!=$C0;
  $val_tot++; $val_bad++ if sum0(@{ep($e0,'adv_flag_rate')})!=$A0;
  for my $t (@TS) {
    my $e=$EV{$det}{$t}; my($th,$w)=($e->{theta},$e->{window}); my @labs=grep { $FA{$det}{$t}{$_} } ('','_log','_margin0.5');
    my $Cd=sum0(@{$DC{$det}{$t}}); my $Ad=sum0(@{$DA{$det}{$t}});
    my @fe=map { ep($FA{$det}{$t}{$_},'adv_flag_rate') } @labs; my $Fd=0;
    for my $i (0..$#{$fe[0]}) { $Fd+=(grep { $_->[$i] } @fe)?1:0; }
    my ($best,$bestw,$bestth)=(99,0,0);
    for my $q (@$p0) { if ($q->[2]>=$Cd && $q->[4]<$best) { ($best,$bestw,$bestth)=($q->[4],$q->[0],$q->[1]); } }
    my $best2=99; for my $q (@$p0) { if ($q->[2]>=$Cd && $q->[3]>=$Ad && $q->[4]<$best2) { $best2=$q->[4]; } }
    my $pt=pts($det,$t,\@labs);
    my $fd_f=99; for my $q (@$pt) { $fd_f=$q->[4] if $q->[2]>=$C0 && $q->[4]<$fd_f; }
    my $f0_f=99; for my $q (@$p0) { $f0_f=$q->[4] if $q->[2]>=$C0 && $q->[4]<$f0_f; }
    my $fd_c=99; for my $q (@$pt) { $fd_c=$q->[4] if $q->[2]>=$Cd && $q->[4]<$fd_c; }
    printf $C "%s,%d,%d,%.5g,%d,%.5g,%d,%d,%d,%d,%d,%d,%d,%d,%.3f,%d,%d,%d\n",$det,$t,$w,$th,$w0,$th0,$C0,$A0,$F0own,$Cd,$Ad,$Fd,$best,$best2,($th0?$bestth/$th0:0),$bestw,$fd_f,$f0_f;
    (my $a=$det)=~s/ .*//;
    for my $k ('ALL',$a) {
      my $g=($AGG{$k}{$t}//={}); $g->{n}++; $g->{Fd}+=$Fd; $g->{F0}+=$best; $g->{F02}+=$best2; $g->{Cd}+=$Cd; $g->{C0}+=$C0; $g->{F0own}+=$F0own; $g->{Fdf}+=$fd_f; $g->{F0f}+=$f0_f; $g->{Fdc}+=$fd_c;
      $g->{win}++ if $Fd<$best; $g->{tie}++ if $Fd==$best; $g->{lose}++ if $Fd>$best;
    }
  }
}
close $C;
print "validazione a t*=0 (punteggi deterministici contro decisioni salvate): $val_bad discordanze su $val_tot\n";
print "gruppo t* | blocchi puliti 0->d | FA senza difesa, difesa, solo theta/w con stessa rilevazione (e stessa sotto attacco) | difesa batte/pari/perde | frontiere a parita' di C0: difesa, senza | frontiera difesa a Cd\n";
for my $k ('ALL',@ARCH) { for my $t (@TS) {
  my $g=$AGG{$k}{$t}; my $n=$g->{n};
  printf "%-4s %-3d | %5.1f->%5.1f | %5.1f %5.1f %5.1f (%5.1f) | %2d/%2d/%2d | %5.1f %5.1f | %5.1f\n",$k,$t,$g->{C0}/$n,$g->{Cd}/$n,$g->{F0own}/$n,$g->{Fd}/$n,$g->{F0}/$n,$g->{F02}/$n,$g->{win}//0,$g->{tie}//0,$g->{lose}//0,$g->{Fdf}/$n,$g->{F0f}/$n,$g->{Fdc}/$n;
} }

# ---------- PUNTO 3
sub signflip {
  my @d=grep { abs($_)>1e-12 } @_; my $k=@d; return 1 unless $k;
  my $s=sum0(@d); my $obs=abs($s); my @sg=(1)x$k; my $cnt=0; my $tot=2**$k;
  for my $i (0..$tot-1) {
    $cnt++ if abs($s)>=$obs-1e-9; last if $i==$tot-1;
    my $j=0; my $x=$i+1; while (!($x&1)) { $x>>=1; $j++; }
    $s-=2*$sg[$j]*$d[$j]; $sg[$j]=-$sg[$j];
  }
  return $cnt/$tot;
}
sub binom2 { my($a,$b)=@_; my $n=$a+$b; return 1 unless $n; my $k=min($a,$b); my $p=0; my $c=1; for my $i (0..$k) { $p+=$c; $c=$c*($n-$i)/($i+1); } return min(1,2*$p/2**$n); }
print "\n== PUNTO 3: test esatti, unita' = blocchi. d = media su blocchi e detector di (difeso - non difeso), episodi\n";
my %FE;
for my $d (@DET) { for my $t (0,@TS) {
  my @labs=grep { $FA{$d}{$t}{$_} } ('','_log','_margin0.5'); my @fe=map { ep($FA{$d}{$t}{$_},'adv_flag_rate') } @labs;
  $FE{$d}{$t}=[map { my $i=$_; (grep { $_->[$i] } @fe)?1:0 } 0..$#{$fe[0]}];
} }
my $NF=scalar @{$FE{'ae s7'}{0}};
open(my $T,'>',"$OUT/test_esatti.csv") or die;
print $T "gruppo,t_star,misura,differenza,n_blocchi_non_nulli,p_signflip,detector_con_p05_McNemar\n";
for my $k ('ALL',@ARCH) {
  my @set=$k eq 'ALL'?@DET:grep { /^$k / } @DET;
  for my $t (@TS) { for my $m ('rilevazione pulita','evasione attaccata','falso allarme attaccato') {
    my ($U,$V,$nb)= $m eq 'rilevazione pulita'?(sub { $UC{$_[0]} },sub { $DC{$_[0]}{$t} },$NB): $m eq 'evasione attaccata'?(sub { $UA{$_[0]} },sub { $DA{$_[0]}{$t} },$NB):(sub { $FE{$_[0]}{0} },sub { $FE{$_[0]}{$t} },$NF);
    my @d; my $sig=0;
    for my $i (0..$nb-1) { push @d,sum0(map { $V->($_)->[$i]-$U->($_)->[$i] } @set)/@set; }
    for my $x (@set) { my($l,$g)=(0,0); for my $i (0..$nb-1) { my $e=$V->($x)->[$i]-$U->($x)->[$i]; $l++ if $e<0; $g++ if $e>0; } $sig++ if binom2($l,$g)<0.05; }
    my $p=signflip(@d); my $nz=grep { abs($_)>1e-12 } @d; my $mean=sum0(@d)/@d;
    printf $T "%s,%d,%s,%.4f,%d,%.5f,%d\n",$k,$t,$m,$mean,$nz,$p,$sig;
    printf "%-5s t*=%-2d %-24s d=%+.3f (%+.2f blocchi) non nulli %2d p=%.5f detector p<.05 %d/%d\n",$k,$t,$m,$mean,$mean*$nb,$nz,$p,$sig,scalar @set;
  } }
}
close $T;
print "\n== kappa 0.1, seed 7: episodi falso allarme (mean/log/m0.5 -> aggiungendo m0.1), solo dove cambia\n";
for my $d (grep { / s7$/ } @DET) { for my $t (@TS) {
  next unless $FA{$d}{$t}{'_margin0.1'}; my $f=ep($FA{$d}{$t}{'_margin0.1'},'adv_flag_rate'); my $a=sum0(@{$FE{$d}{$t}}); my $b=0;
  for my $i (0..$#$f) { $b++ if $f->[$i]||$FE{$d}{$t}[$i]; }
  print "$d t*=$t: $a -> $b\n" if $b!=$a;
} }
# P3 sull'AE s7
print "\n== P3, AE s7, budget 0.05: varianti (goal, t*, righe pulite->attaccate, episodi puliti->attaccati)\n";
for my $t (0,5,20,50) { for my $v ("actfree_full_a0.10_eot1_it200","actfree_full_a0.10_eot5_it200","causal_full_a0.10_eot5_it200","noise_full_a0.10_eot5_it200","rowswindow_full_a0.10_eot5_it200","full_a0.10_eot5_it200","full_a0.10_eot1_it200") { for my $goal ('evasion','false_alarm') {
  my $f="$P2/swatchrono_ae_s7/range0.05/t$t/$v/$goal/per_target.json"; my $p=load($f) or next;
  my $mc=sum0(@{$p->{clean_flag_rate}})/@{$p->{clean_flag_rate}}; my $ma=sum0(@{$p->{adv_flag_rate}})/@{$p->{adv_flag_rate}};
  printf "t*=%-2d %-34s %-11s w=%-2d theta=%.4f righe %.3f->%.3f episodi %d->%d\n",$t,$v,$goal,$p->{window},$p->{theta},$mc,$ma,sum0(@{ep($p,'clean_flag_rate')}),sum0(@{ep($p,'adv_flag_rate')});
} } }
