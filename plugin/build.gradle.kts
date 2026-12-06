import groovy.json.JsonOutput
import groovy.json.JsonSlurper
import java.security.MessageDigest
import java.util.HexFormat

plugins {
    kotlin("jvm") version "2.4.10"
}

group = "oneimagevtuber.finish"
version = providers.gradleProperty("psd2live.pluginVersion").orNull ?: "0.1.0"

kotlin {
    jvmToolchain(21)
}

repositories {
    mavenCentral()
}

val sdkDirPath: String = providers.gradleProperty("psd2live.sdkDir").orNull
    ?: System.getenv("PSD2LIVE_SDK_DIR")
    ?: throw GradleException("Missing -Ppsd2live.sdkDir=<dir> or PSD2LIVE_SDK_DIR")

dependencies {
    implementation(fileTree(sdkDirPath) { include("*.jar") })
}

val workerJar by tasks.registering(Jar::class) {
    dependsOn(configurations.runtimeClasspath)
    archiveClassifier.set("worker")
    isPreserveFileTimestamps = false
    isReproducibleFileOrder = true
    duplicatesStrategy = DuplicatesStrategy.EXCLUDE
    manifest {
        attributes["Main-Class"] = "oneimagevtuber.finish.PluginWorker"
    }
    from(sourceSets.main.get().output)
    from(configurations.runtimeClasspath.map { files ->
        files.map { if (it.isDirectory) it else zipTree(it) }
    })
    exclude("META-INF/*.SF", "META-INF/*.RSA", "META-INF/*.DSA")
}

tasks.register("pluginPackage") {
    dependsOn(workerJar)
    val metaFile = layout.projectDirectory.file("plugin-meta.json")
    val outputDir = layout.buildDirectory.dir("plugin")
    val resolvedVersion = project.version.toString()
    inputs.file(metaFile)
    inputs.file(workerJar.flatMap { it.archiveFile })
    inputs.property("pluginVersion", resolvedVersion)
    outputs.dir(outputDir)
    doLast {
        val directory = outputDir.get().asFile.apply { mkdirs() }
        val jar = workerJar.get().archiveFile.get().asFile
        val payload = directory.resolve("worker.jar")
        jar.copyTo(payload, overwrite = true)
        val digest = HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(payload.readBytes()))
        @Suppress("UNCHECKED_CAST")
        val meta = JsonSlurper().parse(metaFile.asFile) as MutableMap<String, Any?>
        meta["version"] = resolvedVersion
        meta["commands"] = mapOf("jvm" to listOf("\$JAVA", "-jar", "worker.jar"))
        meta["files"] = mapOf("worker.jar" to digest)
        directory.resolve("plugin.json").writeText(JsonOutput.prettyPrint(JsonOutput.toJson(meta)) + "\n")
    }
}
