#!/usr/bin/perl
# analysis_threshold_curve.pl -- validation of the defended decisions and the
# undefended threshold curve.
#
# Read-only analysis of the phase-2 per_target.json records (budget 0.05, final split,
# 18 detectors). Prints (i) how many target blocks of the defended arms get a different
# decision when it is recomputed from the stored mean scores (centred window of w scores,
# a block is flagged iff theta < its critical score) than from the per-draw majority, and
# (ii) the undefended detectors with theta = k x theta_original, same k for every
# detector, w unchanged: clean (C), attacked (A), false-alarm attack (F) and alarms
# without any attack (B), in blocks (/18, /18, /19, /19), averaged per architecture.
# Feeds the thesis section on raising theta alone as the competing explanation.
#
# Usage:   perl tools/purification_analysis/analysis_threshold_curve.pl PHASE2_DIR > summary.txt
#   PHASE2_DIR  outputs/purification/phase2 (or an extracted archive of it)
# Writes nothing but standard output. Needs only Perl and core modules.
use strict; use warnings; use JSON::PP; use List::Util qw(max sum0);
my ($P2)=@ARGV;
die "usage: perl $0 PHASE2_DIR > summary.txt\n" unless @ARGV==1 && -d $P2;
my @ARCH=qw(ae cnn dnn lstm gru lin); my @SEEDS=(7,21,42); my @TS=(5,20,50);
sub load { my $f=shift; open(my $h,'<',$f) or return undef; local $/; my $t=<$h>; close $h; return decode_json($t); }
sub dir_of { my($run,$t,$lab,$goal)=@_; my $e=$t==0?1:5; return "$P2/$run/range0.05/t$t/full_a0.10_eot${e}_it200$lab/$goal/per_target.json"; }
sub blocks_of { my $tg=shift; my @b=([0]); for my $i (1..$#$tg) { if ($tg->[$i]-$tg->[$i-1]>1) { push @b,[$i] } else { push @{$b[-1]},$i } } return \@b; }
sub crit1 { my($p,$key,$w)=@_; my %pos; my $sc=$p->{scored}; @pos{@$sc}=(0..$#$sc); my $s=$p->{$key}; my $tg=$p->{targets}; my $hi=int(($w-1)/2); my $lo=$hi-$w+1; my @cb;
  for my $bl (@{blocks_of($tg)}) { my $best=-1; for my $i (@$bl) { my $t=$tg->[$i]; my $m=9e99; for my $d ($lo..$hi) { my $k=$pos{$t+$d}; next unless defined $k; $m=$s->[$k] if $s->[$k]<$m; } $best=$m if $m>$best; } push @cb,$best; } return \@cb; }
sub ep { my($p,$key)=@_; my $r=$p->{$key}; return [map { my $bl=$_; (grep { $r->[$_]>0.5 } @$bl)?1:0 } @{blocks_of($p->{targets})}]; }
sub count { my($c,$th)=@_; return scalar grep { $th<$_ } @$c; }
# 1. validazione: decisioni da punteggi medi contro decisioni per estrazione, casi difesi
my %bad; my %tot; 
for my $s (@SEEDS) { for my $a (@ARCH) { my $run="swatchrono_${a}_s$s"; for my $t (@TS) {
  for my $g ('evasion','false_alarm') { my $p=load(dir_of($run,$t,'',$g)); my($th,$w)=($p->{theta},$p->{window});
    for my $pair (['clean_score','clean_flag_rate'],['adv_score','adv_flag_rate']) { my $c=crit1($p,$pair->[0],$w); my $e=ep($p,$pair->[1]); my $k="$g $pair->[0]";
      for my $i (0..$#$e) { $tot{$k}++; $bad{$k}++ if (($th<$c->[$i])?1:0)!=$e->[$i]; } } } } } }
print "== validazione casi difesi: blocchi discordanti fra punteggio medio e maggioranza delle estrazioni\n"; for my $k (sort keys %tot) { printf "%-24s %d su %d\n",$k,$bad{$k}//0,$tot{$k}; }
# 2. curva con k fisso per tutti i detector, w originale
my @K=(1,1.25,1.5,2,3,5,10,20,50,100); my %CUR;
for my $s (@SEEDS) { for my $a (@ARCH) { my $run="swatchrono_${a}_s$s"; my $e=load(dir_of($run,0,'','evasion')); my($th,$w)=($e->{theta},$e->{window});
  my $cc=crit1($e,'clean_score',$w); my $ca=crit1($e,'adv_score',$w); my @f;
  for my $lab ('','_log') { my $p=load(dir_of($run,0,$lab,'false_alarm')) or next; my $c=crit1($p,'adv_score',$w); for my $i (0..$#$c) { $f[$i]=max($f[$i]//-1,$c->[$i]); } }
  my $p=load(dir_of($run,0,'','false_alarm')); my $fb=crit1($p,'clean_score',$w);
  for my $k (@K) { for my $g ('ALL',$a) { my $h=($CUR{$g}{$k}//={}); $h->{n}++; $h->{C}+=count($cc,$k*$th); $h->{A}+=count($ca,$k*$th); $h->{F}+=count(\@f,$k*$th); $h->{B}+=count($fb,$k*$th); } } } }
print "\n== curva senza difesa: theta = k x theta originale, w originale, stesso k per tutti (medie in blocchi; C pulito /18, A attaccato /18, F falso allarme attaccato /19, B allarmi senza attacco /19)\n";
for my $g ('ALL',@ARCH) { print "$g:\n"; for my $k (@K) { my $h=$CUR{$g}{$k}; printf "  k=%-5s C %5.1f  A %5.1f  F %5.1f  B %4.1f\n",$k,$h->{C}/$h->{n},$h->{A}/$h->{n},$h->{F}/$h->{n},$h->{B}/$h->{n}; } }
