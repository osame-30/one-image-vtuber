package oneimagevtuber.finish

import io.github.psd2live.algorithm.worker.AlgorithmWorker
import io.github.psd2live.core.modifier.ChangingModifierAlgorithmPlugin
import io.github.psd2live.core.modifier.ModifierAlgorithmContext
import io.github.psd2live.core.modifier.ModifierModelChanges
import io.github.psd2live.core.modifier.ModifierObjectChanges
import io.github.psd2live.core.modifier.ModifierObjectUpdate
import io.github.psd2live.core.modifier.RigModifierInstance
import io.github.psd2live.format.model.Channel
import io.github.psd2live.format.model.ChannelValue
import io.github.psd2live.format.model.Deformer
import io.github.psd2live.format.model.Floats
import io.github.psd2live.format.model.Ints
import io.github.psd2live.format.model.KeyAxis
import io.github.psd2live.format.model.KeyCell
import io.github.psd2live.format.model.KeyGrid
import io.github.psd2live.format.model.Mesh
import io.github.psd2live.format.model.RigIR
import kotlinx.serialization.json.floatOrNull
import kotlinx.serialization.json.jsonPrimitive
import kotlin.math.abs

/**
 * 奥の耳を隠す：顔を横に向けたとき、奥になる耳を、角度 X に合わせて消していく（半分の角度で半分、その 2 倍で消える）。
 * 耳のメッシュの不透明度のキー（角度 X だけ）を書く。モディファイアなので、モデルを作り直しても残る。
 * 手前の耳と輪郭線は、まだ「仕上げ.bat」で（ここでは触らない）。
 */
const val TYPE = "oneimagevtuber.finish/far_ear"
private const val ANGLE_X = "ParamAngleX"

/** 不透明度。farSign：角度 X がこの向きのとき、この耳が奥になる（+1 か -1）。 */
fun fade(x: Float, farSign: Int, half: Float, strength: Float): Float {
    if (x * farSign <= 0f) return 1f
    val f = (1f - abs(x) / (2f * half)).coerceIn(0f, 1f)   // 0° で 1、half で 0.5、2×half で 0
    return 1f - strength * (1f - f)
}

/** 角度 X のキー：0、±half、±2×half と、パラメータの両端（その範囲の中だけ）。 */
fun fadeKeys(min: Float, max: Float, half: Float): List<Float> =
    (listOf(min, max) + listOf(-2, -1, 0, 1, 2).map { it * half }).filter { it in min..max }.distinct().sorted()

class FarEar : ChangingModifierAlgorithmPlugin {
    override fun changes(
        input: RigIR,
        instance: RigModifierInstance,
        context: ModifierAlgorithmContext,
        checkpoint: () -> Unit,
    ): ModifierModelChanges {
        val strength = instance.config["strength"]?.jsonPrimitive?.floatOrNull ?: 1f
        val half = (instance.config["half_angle"]?.jsonPrimitive?.floatOrNull ?: 15f).coerceAtLeast(1f)
        val angle = input.parameters.firstOrNull { it.id == ANGLE_X } ?: return ModifierModelChanges()
        val deformers = input.deformers.associateBy { it.id }
        val ears = earMeshes(input, instance, deformers)
        if (ears.isEmpty() || strength <= 0f) return ModifierModelChanges()

        val rightward = faceMovesRight(input, ears, deformers, angle.max)
        val updates = ears.mapNotNull { mesh ->
            checkpoint()
            val left = onScreenLeft(mesh, ears, input, deformers) ?: return@mapNotNull null
            // 顔は向く方へ動く。向いた先の側の耳が奥になる。
            val farSign = if (left == rightward) -1 else 1
            val old = mesh.channels[Channel.OPACITY]
            // ponytail: ほかの軸のキーがすでにある不透明度は、混ぜ方が決められないので触らない。
            if (old != null && old.axes.any { it.parameter != ANGLE_X }) return@mapNotNull null
            val keys = fadeKeys(angle.min, angle.max, half)
            val grid = KeyGrid<ChannelValue>(
                listOf(KeyAxis(ANGLE_X, Floats.of(keys.toFloatArray()))),
                keys.mapIndexed { i, x -> KeyCell<ChannelValue>(Ints.of(intArrayOf(i)), ChannelValue.Scalar(fade(x, farSign, half, strength))) },
            )
            ModifierObjectUpdate(mesh, mesh.copy(channels = mesh.channels + (Channel.OPACITY to grid)))
        }
        return ModifierModelChanges(meshes = ModifierObjectChanges(updated = updates))
    }
}

/** 対象に選ばれたメッシュ。選ばれていなければ、psd2live が耳に付けるワープ（Ear Occlusion）の下のメッシュ。 */
private fun earMeshes(rig: RigIR, instance: RigModifierInstance, deformers: Map<String, Deformer>): List<Mesh> {
    val ids = instance.targets.mapTo(HashSet()) { it.id }
    if (ids.isNotEmpty()) return rig.meshes.filter { it.id in ids }
    return rig.meshes.filter { m ->
        deformers[m.parent]?.name?.contains("Ear Occlusion", ignoreCase = true) == true || m.name.startsWith("ears", ignoreCase = true)
    }
}

private fun chain(id: String?, deformers: Map<String, Deformer>): List<Deformer> =
    generateSequence(id?.let { deformers[it] }) { d -> d.parent?.let { deformers[it] } }.toList()

/** ワープの格子の、角度 X がこの値（ほかの軸は止まった姿）のときの横の平均。 */
private fun meanX(w: Deformer.Warp, rig: RigIR, angleX: Float): Float? {
    val lattice = w.lattice ?: return null
    val want = lattice.axes.map { a ->
        val v = if (a.parameter == ANGLE_X) angleX else rig.restPose[a.parameter]
            ?: rig.parameters.firstOrNull { it.id == a.parameter }?.default ?: 0f
        (0 until a.keys.size).minByOrNull { abs(a.keys[it] - v) } ?: 0
    }
    val cell = lattice.cells.firstOrNull { c -> want.indices.all { c.coordinate[it] == want[it] } } ?: return null
    val p = cell.form.points
    return (0 until p.size step 2).map { p[it] }.average().toFloat()
}

/** 角度 X を最大にしたとき、顔が画面の右へ動くか。耳より上の、角度 X のキーを持つワープ（顔のワープ）で測る。
 *  測れなければ Live2D の決まり（右へ動く）。 */
private fun faceMovesRight(rig: RigIR, ears: List<Mesh>, deformers: Map<String, Deformer>, max: Float): Boolean {
    val chains = ears.map { chain(it.parent, deformers).drop(1) }        // drop(1)：耳ごとのワープは除く
    val common = chains.first().filter { d -> chains.all { c -> c.any { it.id == d.id } } }
    val face = common.filterIsInstance<Deformer.Warp>().firstOrNull { w -> w.lattice?.axes?.any { it.parameter == ANGLE_X } == true }
        ?: return true
    val dx = (meanX(face, rig, max) ?: return true) - (meanX(face, rig, 0f) ?: return true)
    return dx >= 0f
}

/** 耳が画面の左にあるか。耳が 2 つなら、耳ごとのワープの位置で比べる。1 つなら名前（psd2live の R は画面の左）。 */
private fun onScreenLeft(mesh: Mesh, ears: List<Mesh>, rig: RigIR, deformers: Map<String, Deformer>): Boolean? {
    val x = { m: Mesh -> (deformers[m.parent] as? Deformer.Warp)?.let { meanX(it, rig, 0f)?.toDouble() } }
    val others = ears.filter { it.id != mesh.id }.mapNotNull(x)
    val mine = x(mesh)
    if (mine != null && others.isNotEmpty()) return mine < others.average()
    val n = mesh.name.lowercase()
    return when {
        n.endsWith("-r") || n.endsWith("_r") || mesh.id.endsWith("R") -> true
        n.endsWith("-l") || n.endsWith("_l") || mesh.id.endsWith("L") -> false
        else -> null
    }
}

object PluginWorker {
    @JvmStatic
    fun main(args: Array<String>) {
        AlgorithmWorker.run(mapOf((TYPE to 1) to FarEar()))
    }
}
